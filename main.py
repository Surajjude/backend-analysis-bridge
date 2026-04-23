import asyncio
import base64
import json
import math
import os
import urllib.request
import time
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

app = FastAPI()

# Download the model automatically if it isn't present
MODEL_PATH = 'face_landmarker.task'
if not os.path.exists(MODEL_PATH):
    print("Downloading face_landmarker.task model...")
    url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    urllib.request.urlretrieve(url, MODEL_PATH)
    print("Download complete.")

# Initialize MediaPipe Tasks FaceLandmarker
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1,
)
face_landmarker = vision.FaceLandmarker.create_from_options(options)

def euclidean_distance(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

def process_frame(image_bytes: str, state: dict) -> dict:
    try:
        # Strip potential "data:image/jpeg;base64," prefix from the frontend string
        if "," in image_bytes:
            image_bytes = image_bytes.split(',')[1]
            
        nparr = np.frombuffer(base64.b64decode(image_bytes), np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return {"status": "no_face_detected"}

        # Convert the BGR image (OpenCV default) to RGB (MediaPipe requirement)
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)
        
        # Process image
        results = face_landmarker.detect(mp_image)

        if not results.face_landmarks:
            return {"status": "no_face_detected"}

        # FaceLandmarker returns landmarks as a list (one for each face)
        landmarks = results.face_landmarks[0]
        
        # Get image dimensions to convert normalized coordinates to pixel coordinates
        h, w, _ = img.shape
        def get_pt(idx):
            return (int(landmarks[idx].x * w), int(landmarks[idx].y * h))

        # Calculate base dimensions for calibration buffer
        # 1. Mouth & Nose
        p13 = get_pt(13); p14 = get_pt(14)
        p61 = get_pt(61); p291 = get_pt(291)
        mouth_width_dist = euclidean_distance(p61, p291)
        mouth_open_dist = euclidean_distance(p13, p14)
        mouth_open_ratio = mouth_open_dist / mouth_width_dist if mouth_width_dist > 0 else 0
        
        p1 = get_pt(1) # Nose tip
        p10 = get_pt(10) # Forehead
        head_tilt_y = abs(p10[1] - p1[1])
        corner_elev = abs(p61[1] - p13[1]) 
        
        # 2. Eyes & EAR
        p33 = get_pt(33); p133 = get_pt(133)
        p362 = get_pt(362); p263 = get_pt(263)
        left_eye_width = euclidean_distance(p33, p133)
        right_eye_width = euclidean_distance(p362, p263)
        
        p159 = get_pt(159); p145 = get_pt(145) 
        p386 = get_pt(386); p374 = get_pt(374) 
        ear_left = euclidean_distance(p159, p145) / left_eye_width if left_eye_width > 0 else 0
        ear_right = euclidean_distance(p386, p374) / right_eye_width if right_eye_width > 0 else 0
        ear = (ear_left + ear_right) / 2.0
        
        # 3. Brows
        p107 = get_pt(107) # left brow
        p55 = get_pt(55) # left inner brow
        p285 = get_pt(285) # right inner brow
        brow_height = abs(p159[1] - p107[1])
        brow_dist = euclidean_distance(p55, p285)

        current_time = time.time()
        
        # --- 0. Baseline Calibration logic (First 3 Seconds) ---
        if "start_time" not in state:
            state["start_time"] = current_time
            state["calibration_data"] = []
            state["is_calibrating"] = True
            
        elapsed = current_time - state["start_time"]
        
        if state.get("is_calibrating", True):
            if elapsed <= 3.0:
                # Within the 3-second calibration window
                state["calibration_data"].append({
                    "mouth_width": mouth_width_dist,
                    "ear": ear,
                    "corner_elev": corner_elev,
                    "head_tilt_y": head_tilt_y,
                    "brow_height": brow_height,
                    "brow_dist": brow_dist
                })
                # Pause active scoring, return calibrating flag
                return {
                    "looking_at_camera": True, # keep UI happy
                    "is_smiling": False,
                    "mouth_open_ratio": 0.0,
                    "confidence": 0.0,
                    "nervousness": 0.0,
                    "neutral": 1.0,
                    "status": "calibrating"
                }
            else:
                # final calibration 
                calib = state["calibration_data"]
                if len(calib) > 0:
                    state["base_mouth"] = sum(c["mouth_width"] for c in calib) / len(calib)
                    state["base_ear"] = sum(c["ear"] for c in calib) / len(calib)
                    state["base_corner_elev"] = sum(c["corner_elev"] for c in calib) / len(calib)
                    state["base_head_tilt"] = sum(c["head_tilt_y"] for c in calib) / len(calib)
                    state["base_brow_height"] = sum(c["brow_height"] for c in calib) / len(calib)
                    state["base_brow_dist"] = sum(c["brow_dist"] for c in calib) / len(calib)
                else:
                    state["base_mouth"] = mouth_width_dist 
                    state["base_ear"] = ear
                    state["base_corner_elev"] = corner_elev
                    state["base_head_tilt"] = head_tilt_y
                    state["base_brow_height"] = brow_height
                    state["base_brow_dist"] = brow_dist
                    
                state["is_calibrating"] = False
                print(f"--- Calibration Complete! ---")

        # --- Base Metrics finalized. Running Standard Pipeline ---
        # Gaze tracking mapping legacy
        p468 = get_pt(468); p473 = get_pt(473)
        iris_left_to_inner = euclidean_distance(p468, p133)
        left_ratio = iris_left_to_inner / left_eye_width if left_eye_width > 0 else 0
        iris_right_to_inner = euclidean_distance(p473, p362)
        right_ratio = iris_right_to_inner / right_eye_width if right_eye_width > 0 else 0
        looking_at_camera = (0.35 < left_ratio < 0.65) and (0.35 < right_ratio < 0.65)
        
        # Step 1: Primary Emotion Detection
        mouth_width_increase = max(0, mouth_width_dist - state["base_mouth"]) / state["base_mouth"]
        corner_elev_changed = max(0, state["base_corner_elev"] - corner_elev) / state["base_corner_elev"] if state["base_corner_elev"] > 0 else 0
        happy = min(1.0, mouth_width_increase * 2.0 + corner_elev_changed * 2.0)
        is_smiling = happy > 0.4
        
        ear_increase = max(0, ear - state["base_ear"]) / state["base_ear"]
        brow_elev_increase = max(0, brow_height - state["base_brow_height"]) / state["base_brow_height"] if state["base_brow_height"] > 0 else 0
        fear = min(1.0, ear_increase * 2.0 + brow_elev_increase * 2.0)
        
        brow_dist_decrease = max(0, state["base_brow_dist"] - brow_dist) / state["base_brow_dist"] if state["base_brow_dist"] > 0 else 0
        stress = min(1.0, brow_dist_decrease * 4.0)
        
        ear_decrease = max(0, state["base_ear"] - ear) / state["base_ear"]
        head_tilt_down = max(0, head_tilt_y - state["base_head_tilt"]) / state["base_head_tilt"] if state["base_head_tilt"] > 0 else 0
        fatigue = min(1.0, ear_decrease * 2.0 + head_tilt_down * 2.0)
        
        primary_neutral = max(0.0, 1.0 - max(happy, fear, stress, fatigue))
        
        emotions = {
            "Happy": happy,
            "Fear": fear,
            "Stress": stress,
            "Fatigue": fatigue,
            "Neutral": primary_neutral
        }

        # Step 2: Weighted Mapping to Interview Metrics
        def calculate_interview_metrics(primary_emotions):
            c = (primary_emotions["Happy"] * 0.5) + (primary_emotions["Neutral"] * 0.5) - (primary_emotions["Fear"] * 0.3)
            n = (primary_emotions["Fear"] * 0.7) + (primary_emotions["Stress"] * 0.3)
            
            c = max(0.0, min(1.0, c))
            n = max(0.0, min(1.0, n))
            neut = max(0.0, 1.0 - (c + n))
            return c, n, neut
            
        conf, nerv, neut = calculate_interview_metrics(emotions)
        
        # Look away penalty (decay over 2 frames logic simplified via direct clamp)
        if not looking_at_camera:
            conf = min(conf, 0.2)
            nerv = max(nerv, 0.4)

        # Step 3: Temporal Smoothing (Moving Average of last 5 frames)
        if "score_history" not in state:
            state["score_history"] = []
            
        state["score_history"].append((conf, nerv, neut))
        if len(state["score_history"]) > 5:
            state["score_history"].pop(0)

        avg_conf = sum(s[0] for s in state["score_history"]) / len(state["score_history"])
        avg_nerv = sum(s[1] for s in state["score_history"]) / len(state["score_history"])
        avg_neut = sum(s[2] for s in state["score_history"]) / len(state["score_history"])
        
        return {
            "looking_at_camera": bool(looking_at_camera),
            "is_smiling": bool(is_smiling),
            "mouth_open_ratio": round(mouth_open_ratio, 3),
            "confidence": float(avg_conf),
            "nervousness": float(avg_nerv),
            "neutral": float(avg_neut),
            "emotions": emotions,
            "status": "success"
        }
    except Exception as e:
        # Graceful fallback logic on error/corrupted frames
        return {"status": "error", "message": str(e)}

def generate_session_report(session_data):
    if not session_data:
        print("No frames analyzed in this session.")
        return
        
    total_frames = len(session_data)
    avg_conf = sum(f["confidence"] for f in session_data) / total_frames
    avg_nerv = sum(f["nervousness"] for f in session_data) / total_frames
    avg_neut = sum(f["neutral"] for f in session_data) / total_frames
    avg_stress = sum(f.get("emotions", {}).get("Stress", 0.0) for f in session_data) / total_frames
    
    # Create a list for verdict parts
    verdict_parts = []
    
    if avg_conf > 0.75:
        verdict_parts.append("exuded high confidence")
    elif avg_conf < 0.3:
        verdict_parts.append("appeared somewhat disengaged")
    else:
        verdict_parts.append("maintained a professional baseline")
    
    if avg_nerv > 0.6:
        verdict_parts.append("while showing significant signs of anxiety")
    elif avg_nerv > 0.3:
        verdict_parts.append("with occasional moments of nervousness")
    
    if avg_stress > 0.5:
        verdict_parts.append("and appeared stressed during certain segments")
    
    # Join the parts into a natural sentence
    verdict = "The user " + " ".join(verdict_parts) + "."
    report = {
        "total_frames": total_frames,
        "averages": {
            "confidence": round(avg_conf, 2),
            "nervousness": round(avg_nerv, 2),
            "neutral": round(avg_neut, 2)
        },
        "verdict": verdict
    }
    
    with open("interview_summary.json", "w") as f:
        json.dump(report, f, indent=2)
        
    print("Session report saved to interview_summary.json")

@app.websocket("/ws/visual-analysis")
async def process_video_stream(websocket: WebSocket):
    await websocket.accept()
    session_data = []
    state = {} # Per-connection state
    
    try:
        while True:
            # Receive base64 string from the Next.js client
            data = await websocket.receive_text()
            
            # Execute mediapipe processing in a separate thread so we don't block the async loop
            # Pass our state object to maintain tracking across frames
            result = await asyncio.to_thread(process_frame, data, state)
            
            if result.get("status") == "success":
                session_data.append(result)
                frame_count = len(session_data)
                emotions = result.get("emotions", {})
                print(f"Frame {frame_count} detected: Happy: {emotions.get('Happy', 0):.2f}, Fear: {emotions.get('Fear', 0):.2f}, Stress: {emotions.get('Stress', 0):.2f}, Fatigue: {emotions.get('Fatigue', 0):.2f}")
                print(f"Metrics -> Conf: {result.get('confidence'):.2f}, Nerv: {result.get('nervousness'):.2f}, Neut: {result.get('neutral'):.2f}")
            
            # Send only basic details back to frontend UI instead of the huge full JSON
            frontend_payload = {
                "looking_at_camera": result.get("looking_at_camera", False),
                "is_smiling": result.get("is_smiling", False),
                "status": result.get("status")
            }
            await websocket.send_json(frontend_payload)
            
    except WebSocketDisconnect:
        print("Client disconnected. Generating session report...")
        generate_session_report(session_data)
    except Exception as e:
        print(f"Error in websocket loop: {e}")
        try:
            await websocket.close()
        except:
            pass

# Reinforcement Meme Optimizer (Local Version)
# Run this on your local machine!

import os
import sys
import time
import cv2
import numpy as np
import requests
import glob
import random
import json
from dataclasses import dataclass
from typing import List

# ML Imports
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.preprocessing import image as kimage
from tensorflow.keras.models import Model
from sklearn.cluster import KMeans

# MediaPipe
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==========================================
# 1. SMILE DETECTOR
# ==========================================
def download_model():
    url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    if not os.path.exists("face_landmarker.task"):
        print("Downloading Face Landmarker model...")
        r = requests.get(url)
        with open("face_landmarker.task", "wb") as f:
            f.write(r.content)
        print("Model downloaded.")

class SmileDetector:
    def __init__(self, model_path='face_landmarker.task'):
        download_model()
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
            num_faces=1)
        self.detector = vision.FaceLandmarker.create_from_options(options)

    def get_smile_score(self, frame):
        if frame is None: return 0.0
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection_result = self.detector.detect(mp_image)
        
        if detection_result.face_blendshapes:
            blendshapes = detection_result.face_blendshapes[0]
            smile_left = 0.0
            smile_right = 0.0
            for category in blendshapes:
                if category.category_name == 'mouthSmileLeft':
                    smile_left = category.score
                if category.category_name == 'mouthSmileRight':
                    smile_right = category.score
            return (smile_left + smile_right) / 2.0
        return 0.0

# ==========================================
# 2. REINFORCEMENT LEARNING
# ==========================================
class UCB1:
    def __init__(self, n_arms: int, c: float = 1.8):
        self.n_arms = n_arms
        self.c = c
        self.counts = np.zeros(n_arms, dtype=np.int64)
        self.values = np.zeros(n_arms, dtype=np.float64)
        self.total = 0

    def select(self) -> int:
        for a in range(self.n_arms):
            if self.counts[a] == 0: return a
        ucb = self.values + self.c * np.sqrt(np.log(self.total) / self.counts)
        return int(np.argmax(ucb))

    def update(self, arm: int, reward: float):
        self.total += 1
        self.counts[arm] += 1
        n = self.counts[arm]
        self.values[arm] += (reward - self.values[arm]) / n

    def save_to_json(self, filename="meme_preferences.json"):
        data = {
            "n_arms": self.n_arms,
            "counts": self.counts.tolist(),
            "values": self.values.tolist(),
            "total": self.total
        }
        with open(filename, 'w') as f:
            json.dump(data, f)
        print(f"Agent saved to {filename}")

    @classmethod
    def load_from_json(cls, filename="meme_preferences.json"):
        if not os.path.exists(filename):
            print("No saved agent found.")
            return None
        with open(filename, 'r') as f:
            data = json.load(f)
        
        agent = cls(n_arms=data["n_arms"])
        agent.counts = np.array(data["counts"], dtype=np.int64)
        agent.values = np.array(data["values"], dtype=np.float64)
        agent.total = data["total"]
        print(f"Agent loaded from {filename}")
        return agent

# ==========================================
# 3. MEME MANAGEMENT
# ==========================================
@dataclass
class Meme:
    idx: int
    path: str
    cluster_id: int = -1

def extract_features(memes: List[Meme]):
    print("Loading MobileNetV2...")
    base_model = MobileNetV2(weights='imagenet', include_top=False, pooling='avg')
    model = Model(inputs=base_model.input, outputs=base_model.output)
    features = []
    print(f"Extracting features for {len(memes)} memes...")
    for m in memes:
        try:
            img = kimage.load_img(m.path, target_size=(224, 224))
            x = kimage.img_to_array(img)
            x = np.expand_dims(x, axis=0)
            x = preprocess_input(x)
            feat = model.predict(x, verbose=0)
            features.append(feat.flatten())
        except Exception as e:
            print(f"Error {m.path}: {e}")
            features.append(np.zeros(1280))
    return np.array(features)

def cluster_memes(memes: List[Meme], n_clusters=5):
    if len(memes) < n_clusters: n_clusters = len(memes)
    features = extract_features(memes)
    print(f"Clustering into {n_clusters} groups...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(features)
    for i, m in enumerate(memes):
        m.cluster_id = labels[i]
    print("Clustering complete!")
    return n_clusters

def load_memes_from_folder(folder_path="memes"):
    if not os.path.exists(folder_path):
        # Fallback: Create dummy folder if not exists
        os.makedirs(folder_path, exist_ok=True)
        return []
    exts = (".jpg", ".jpeg", ".png", ".webp")
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(folder_path, f"*{e}")))
    return [Meme(i, f) for i, f in enumerate(sorted(files))]

def setup_memes():
    # In local version, we assume 'archive/memes' exists or we use 'memes' folder
    # We will check 'archive/memes' first (from user's zip prep) then 'memes'
    
    paths = [os.path.join("archive", "memes"), "memes"]
    for p in paths:
        if os.path.exists(p) and len(os.listdir(p)) > 0:
            print(f"Loading memes from {p}...")
            return load_memes_from_folder(p)
    
    print("No memes found! Please put images in a 'memes' folder.")
    return []

# ==========================================
# 4. MAIN LOOP (LOCAL)
# ==========================================
def run_local_session(rounds=10):
    # Setup
    memes = setup_memes()
    if not memes: return
    
    n_clusters = cluster_memes(memes, n_clusters=5)
    
    # Try to load existing agent
    bandit = UCB1.load_from_json()
    if bandit is None:
        print("Starting fresh agent...")
        bandit = UCB1(n_arms=n_clusters)
    else:
        if bandit.n_arms != n_clusters:
            print("Warning: Saved agent has different cluster count. Starting fresh.")
            bandit = UCB1(n_arms=n_clusters)
    
    print("Initializing Smile Detector...")
    detector = SmileDetector()
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    cv2.namedWindow("Meme Optimizer", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Meme Optimizer", 1200, 600)
    
    baseline = 0.05
    print("Starting session... Press 'q' to quit early.")

    for r in range(rounds):
        # Select Meme
        cluster_id = bandit.select()
        cluster_memes_list = [m for m in memes if m.cluster_id == cluster_id]
        meme = random.choice(cluster_memes_list) if cluster_memes_list else random.choice(memes)
        
        # Load Meme Image
        meme_img = cv2.imread(meme.path)
        if meme_img is None: continue
        
        # Resize meme to fixed height (e.g., 480)
        h, w = meme_img.shape[:2]
        target_h = 480
        scale = target_h / h
        meme_img = cv2.resize(meme_img, (int(w * scale), target_h))
        
        # Interaction Phase
        start_time = time.time()
        captured_score = 0.0
        
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            # Resize frame to match meme height
            fh, fw = frame.shape[:2]
            f_scale = target_h / fh
            frame_resized = cv2.resize(frame, (int(fw * f_scale), target_h))
            
            # Combine Side-by-Side
            combined = np.hstack((meme_img, frame_resized))
            
            # Overlay Text
            elapsed = time.time() - start_time
            remaining = 3.0 - elapsed
            
            if remaining > 0:
                cv2.putText(combined, f"React in: {remaining:.1f}s", (50, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            else:
                cv2.putText(combined, "Analyzing...", (50, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imshow("Meme Optimizer", combined)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                return

            if elapsed >= 3.0:
                # Capture & Analyze
                captured_score = detector.get_smile_score(frame)
                break
        
        # Feedback Phase
        reward = max(0.0, (captured_score - baseline) * 10.0)
        bandit.update(cluster_id, reward)
        if reward < 0.1: baseline = 0.9 * baseline + 0.1 * captured_score
        
        print(f"Round {r+1}: Cluster {cluster_id} | Score: {captured_score:.3f} | Reward: {reward:.3f}")
        
        # Show Feedback for 1 second
        feedback_start = time.time()
        while time.time() - feedback_start < 1.0:
            ret, frame = cap.read()
            if not ret: break
            
            fh, fw = frame.shape[:2]
            f_scale = target_h / fh
            frame_resized = cv2.resize(frame, (int(fw * f_scale), target_h))
            combined = np.hstack((meme_img, frame_resized))
            
            cv2.putText(combined, f"Score: {captured_score:.2f}", (50, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            cv2.imshow("Meme Optimizer", combined)
            cv2.waitKey(1)

    cap.release()
    cv2.destroyAllWindows()
    
    print("--- Session Finished ---")
    print("Preferences Learned:")
    for i in range(n_clusters):
        print(f"Cluster {i}: Value={bandit.values[i]:.3f} | Count={bandit.counts[i]}")

    # Save Agent
    bandit.save_to_json()

if __name__ == "__main__":
    run_local_session(rounds=10)

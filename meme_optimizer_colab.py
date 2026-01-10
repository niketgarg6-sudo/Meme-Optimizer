# %% [markdown]
# # Reinforcement Meme Optimizer (Final Version)
# 
# **Goal**: An AI that learns your sense of humor.
# **How**: 
# 1. Shows memes.
# 2. Detects smiles using your webcam (MediaPipe Face Landmarker).
# 3. Learns preferences using Reinforcement Learning (UCB1).
# 4. Groups memes automatically using AI (MobileNetV2 + K-Means).

# %% [code]
# ==========================================
# 1. SETUP & DEPENDENCIES
# ==========================================
import os
import sys
import time
import subprocess

print("Installing dependencies... (This may take a minute)")
# Use os.system for robust pip install in Colab
os.system('pip install mediapipe opencv-python-headless numpy matplotlib tensorflow scikit-learn')

# Robust Import Check
try:
    import mediapipe as mp
    import cv2
    import numpy as np
    import requests
    import glob
    import random
    import base64
    import json
    from dataclasses import dataclass
    from typing import List
    from IPython.display import display, Javascript, Image, clear_output
    from google.colab.output import eval_js
    
    # ML Imports
    import tensorflow as tf
    from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
    from tensorflow.keras.preprocessing import image as kimage
    from tensorflow.keras.models import Model
    from sklearn.cluster import KMeans
    
    # MediaPipe Tasks
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    
    print("Dependencies loaded successfully!")
except (ImportError, AttributeError) as e:
    print("\n" + "="*60)
    print(f"CRITICAL ERROR: {e}")
    print("Please go to the menu: Runtime > Restart Session")
    print("Then run this cell again.")
    print("="*60 + "\n")
    raise ImportError("Restart Session Required")

# %% [code]
# ==========================================
# 2. WEBCAM BRIDGE (JavaScript)
# ==========================================
def take_photo(quality=0.8):
    """Captures a frame from the browser's webcam."""
    js = Javascript('''
        async function takePhoto(quality) {
          const div = document.createElement('div');
          const capture = document.createElement('button');
          capture.textContent = 'Capture';
          div.appendChild(capture);

          const video = document.createElement('video');
          video.style.display = 'block';
          const stream = await navigator.mediaDevices.getUserMedia({video: true});

          document.body.appendChild(div);
          div.appendChild(video);
          video.srcObject = stream;
          await video.play();

          // Resize the output to fit the video element.
          google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true);

          // Wait for video to be ready
          await new Promise((resolve) => setTimeout(resolve, 500));

          const canvas = document.createElement('canvas');
          canvas.width = video.videoWidth;
          canvas.height = video.videoHeight;
          canvas.getContext('2d').drawImage(video, 0, 0);
          stream.getVideoTracks()[0].stop();
          div.remove();
          return canvas.toDataURL('image/jpeg', quality);
        }
    ''')
    display(js)
    data = eval_js('takePhoto({})'.format(quality))
    
    binary = base64.b64decode(data.split(',')[1])
    img_array = np.frombuffer(binary, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    return img

# %% [code]
# ==========================================
# 3. SMILE DETECTOR (MediaPipe Face Landmarker)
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

# %% [code]
# ==========================================
# 4. REINFORCEMENT LEARNING (UCB1)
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

# %% [code]
# ==========================================
# 5. MEME MANAGEMENT & CLUSTERING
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
        os.makedirs(folder_path, exist_ok=True)
        return []
    exts = (".jpg", ".jpeg", ".png", ".webp")
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(folder_path, f"*{e}")))
    return [Meme(i, f) for i, f in enumerate(sorted(files))]

def setup_memes():
    print("Select Meme Source:")
    print("1. Upload 'archive.zip' (Recommended)")
    print("2. Use Sample Memes")
    choice = input("Enter 1 or 2: ")
    
    if choice == '1':
        print("Please upload 'archive.zip' now...")
        from google.colab import files
        uploaded = files.upload()
        for fn in uploaded.keys():
            if fn.endswith('.zip'):
                print("Unzipping...")
                os.system(f'unzip -q -o "{fn}" -d memes_tmp')
                os.system('mkdir -p memes')
                os.system(r'find memes_tmp -type f -exec mv {} memes/ \;')
                os.system('rm -rf memes_tmp')
                print("Unzip complete.")
        memes = load_memes_from_folder("memes")
        if not memes:
            print("No images found! Using samples.")
            return download_samples()
        return memes
    else:
        return download_samples()

def download_samples():
    if os.path.exists("memes") and len(os.listdir("memes")) > 0:
         return load_memes_from_folder("memes")
    os.makedirs("memes", exist_ok=True)
    samples = [
        ("https://placehold.co/600x400/222/FFF?text=Dark+Humor", "dark.jpg"),
        ("https://placehold.co/600x400/FFC0CB/000?text=Wholesome", "whole.jpg"),
        ("https://placehold.co/600x400/orange/FFF?text=Cats", "cat.jpg"),
    ]
    memes = []
    print("Downloading samples...")
    for i, (url, fname) in enumerate(samples):
        path = os.path.join("memes", fname)
        if not os.path.exists(path):
            r = requests.get(url)
            with open(path, 'wb') as f: f.write(r.content)
        memes.append(Meme(i, path))
    return memes

# %% [code]
# ==========================================
# 6. MAIN LOOP
# ==========================================
def run_session(rounds=10):
    # Setup
    memes = setup_memes()
    n_clusters = cluster_memes(memes, n_clusters=5)
    
    # Try to load existing agent
    bandit = UCB1.load_from_json()
    if bandit is None:
        print("Starting fresh agent...")
        bandit = UCB1(n_arms=n_clusters)
    else:
        # Ensure cluster count matches
        if bandit.n_arms != n_clusters:
            print("Warning: Saved agent has different cluster count. Starting fresh.")
            bandit = UCB1(n_arms=n_clusters)
    
    print("Initializing Smile Detector...")
    detector = SmileDetector()
    
    # Calibration
    print("Step 1: Calibration. Look at camera with NEUTRAL face.")
    print("Capturing in 3s...")
    time.sleep(1)
    try:
        frame = take_photo()
        baseline = detector.get_smile_score(frame)
        print(f"Baseline: {baseline:.3f}")
    except:
        print("Camera failed. Using default baseline.")
        baseline = 0.05

    # Loop
    for r in range(rounds):
        clear_output(wait=True)
        print(f"--- Round {r+1}/{rounds} ---")
        
        cluster_id = bandit.select()
        cluster_memes_list = [m for m in memes if m.cluster_id == cluster_id]
        meme = random.choice(cluster_memes_list) if cluster_memes_list else random.choice(memes)
        
        print(f"Showing Cluster {cluster_id}")
        display(Image(filename=meme.path))
        
        print("React now! Capturing in 2s...")
        time.sleep(2.0)
        
        try:
            frame = take_photo()
            score = detector.get_smile_score(frame)
            
            # Reward: 0 to 10 scale
            reward = max(0.0, (score - baseline) * 10.0)
            
            print(f"Score: {score:.3f} | Baseline: {baseline:.3f} | Reward: {reward:.3f}")
            bandit.update(cluster_id, reward)
            
            if reward < 0.1: # Update baseline if neutral
                baseline = 0.9 * baseline + 0.1 * score
        except Exception as e:
            print(f"Capture failed: {e}")
        
        time.sleep(1)

    clear_output(wait=True)
    print("--- Session Finished ---")
    print("Preferences Learned:")
    for i in range(n_clusters):
        print(f"Cluster {i}: Value={bandit.values[i]:.3f} | Count={bandit.counts[i]}")
    
    # Save Agent
    bandit.save_to_json()

# %% [code]
# Run it!
run_session(rounds=10)

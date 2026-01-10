# %% [markdown]
# # Reinforcement Meme Optimizer (Colab Edition)
# 
# This notebook implements a "Sense of Humor" AI.
# 1. It shows you a meme.
# 2. It uses your webcam to detect if you smiled.
# 3. It uses a UCB1 Bandit algorithm to learn which categories you like.

# %% [code]
# %% [code]
# 1. Install Dependencies
import os
# We use os.system to mimic !pip which is more robust in Colab for path updates
os.system('pip install mediapipe opencv-python-headless numpy matplotlib')

# %% [code]
# %% [code]
import time
import cv2
import numpy as np
import sys

# Robust Import Check
try:
    import mediapipe as mp
    # Check if solutions exists (verifies successful load)
    _ = mp.solutions.face_mesh
except (ImportError, AttributeError):
    print("\n" + "="*60)
    print("CRITICAL: MediaPipe not loaded correctly.")
    print("Please go to the menu: Runtime > Restart Session")
    print("Then run this cell again.")
    print("="*60 + "\n")
    raise ImportError("Restart Session Required")

import base64
import requests
import glob
import random
from IPython.display import display, Javascript, Image, clear_output
from google.colab.output import eval_js
from dataclasses import dataclass
from typing import List, Tuple

# ML Imports for Clustering
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.preprocessing import image as kimage
from tensorflow.keras.models import Model
from sklearn.cluster import KMeans

# %% [code]
# -----------------------------
# 2. JavaScript Webcam Bridge
# -----------------------------
def take_photo(quality=0.8):
    """
    Captures a frame from the browser's webcam and returns it as a base64 string.
    """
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
    
    # Decode base64 to OpenCV image
    binary = base64.b64decode(data.split(',')[1])
    img_array = np.frombuffer(binary, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    return img

# %% [code]
# %% [code]
# -----------------------------
# 3. Smile Detection (MediaPipe Face Landmarker)
# -----------------------------
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

def download_landmarker_model():
    url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    if not os.path.exists("face_landmarker.task"):
        print("Downloading Face Landmarker model...")
        r = requests.get(url)
        with open("face_landmarker.task", "wb") as f:
            f.write(r.content)
        print("Model downloaded.")

class SmileDetector:
    def __init__(self, model_path='face_landmarker.task'):
        # Ensure model exists
        download_landmarker_model()
        
        # Create BaseOptions
        base_options = python.BaseOptions(model_asset_path=model_path)
        
        # Configure Face Landmarker
        # We explicitly request blendshapes to detect expressions
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
            num_faces=1)
            
        self.detector = vision.FaceLandmarker.create_from_options(options)

    def get_smile_score(self, frame):
        """
        Returns a score from 0.0 to 1.0 based on smile blendshapes.
        """
        if frame is None: 
            return 0.0
            
        # 1. Convert OpenCV image (numpy) to MediaPipe Image
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # 2. Detect
        detection_result = self.detector.detect(mp_image)

        # 3. Extract Smile Score
        if detection_result.face_blendshapes:
            # The blendshapes are a list of categories for the first detected face
            blendshapes = detection_result.face_blendshapes[0]
            
            # We look for 'mouthSmileLeft' and 'mouthSmileRight'
            smile_left = 0.0
            smile_right = 0.0
            
            for category in blendshapes:
                if category.category_name == 'mouthSmileLeft':
                    smile_left = category.score
                if category.category_name == 'mouthSmileRight':
                    smile_right = category.score
            
            # Average the two sides for a robust score
            avg_smile = (smile_left + smile_right) / 2.0
            return avg_smile
            
        return 0.0

# %% [code]
# -----------------------------
# 4. UCB1 Bandit Algorithm
# -----------------------------
class UCB1:
    def __init__(self, n_arms: int, c: float = 1.8):
        self.n_arms = n_arms
        self.c = c
        self.counts = np.zeros(n_arms, dtype=np.int64)
        self.values = np.zeros(n_arms, dtype=np.float64)
        self.total = 0

    def select(self) -> int:
        for a in range(self.n_arms):
            if self.counts[a] == 0:
                return a
        ucb = self.values + self.c * np.sqrt(np.log(self.total) / self.counts)
        return int(np.argmax(ucb))

    def update(self, arm: int, reward: float):
        self.total += 1
        self.counts[arm] += 1
        n = self.counts[arm]
        self.values[arm] += (reward - self.values[arm]) / n

# %% [code]
# -----------------------------
# 5. Meme Management & Clustering
# -----------------------------
@dataclass
class Meme:
    idx: int
    path: str
    cluster_id: int = -1  # Assigned by K-Means

def extract_features(memes: List[Meme]):
    """
    Uses MobileNetV2 to extract features from all memes.
    """
    print("Loading MobileNetV2 for feature extraction...")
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
            print(f"Error processing {m.path}: {e}")
            features.append(np.zeros(1280)) # Fallback zero vector
            
    return np.array(features)

def cluster_memes(memes: List[Meme], n_clusters=5):
    """
    Groups memes into K clusters based on visual similarity.
    """
    if len(memes) < n_clusters:
        n_clusters = len(memes)
        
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
    
    memes = []
    for i, f in enumerate(sorted(files)):
        memes.append(Meme(i, f))
    return memes

def setup_memes():
    print("Select Meme Source:")
    print("1. Use Sample Memes (Download from internet)")
    print("2. Upload 'archive.zip' (Your local memes)")
    
    choice = input("Enter 1 or 2: ")
    
    if choice == '2':
        print("Please upload your 'archive.zip' file now...")
        from google.colab import files
        uploaded = files.upload()
        
        for fn in uploaded.keys():
            if fn.endswith('.zip'):
                print("Unzipping...")
                os.system(f'unzip -q -o "{fn}" -d memes_tmp')
                os.system('mkdir -p memes')
                # Use raw string for the find command to avoid SyntaxWarning
                os.system(r'find memes_tmp -type f -exec mv {} memes/ \;')
                os.system('rm -rf memes_tmp')
                print("Unzip complete.")
                
        memes = load_memes_from_folder("memes")
        if not memes:
            print("No images found! Falling back to samples.")
            return download_sample_memes()
        return memes
    else:
        return download_sample_memes()

def download_sample_memes():
    if os.path.exists("memes") and len(os.listdir("memes")) > 0:
         return load_memes_from_folder("memes")

    os.makedirs("memes", exist_ok=True)
    samples = [
        ("https://placehold.co/600x400/222/FFF?text=Dark+Humor+1", "dark_1.jpg"),
        ("https://placehold.co/600x400/222/FFF?text=Dark+Humor+2", "dark_2.jpg"),
        ("https://placehold.co/600x400/FFC0CB/000?text=Wholesome+1", "whole_1.jpg"),
        ("https://placehold.co/600x400/FFC0CB/000?text=Wholesome+2", "whole_2.jpg"),
        ("https://placehold.co/600x400/orange/FFF?text=Cats+1", "cat_1.jpg"),
        ("https://placehold.co/600x400/orange/FFF?text=Cats+2", "cat_2.jpg"),
    ]
    
    memes = []
    print("Downloading sample memes...")
    for i, (url, fname) in enumerate(samples):
        path = os.path.join("memes", fname)
        if not os.path.exists(path):
            r = requests.get(url)
            with open(path, 'wb') as f:
                f.write(r.content)
        memes.append(Meme(i, path))
    return memes

# %% [code]
# -----------------------------
# 6. Main Interaction Loop
# -----------------------------
def run_session(rounds=10):
    # 1. Setup & Cluster
    memes = setup_memes()
    n_clusters = cluster_memes(memes, n_clusters=5)
    
    # Bandit learns CLUSTERS, not individual memes
    bandit = UCB1(n_arms=n_clusters)
    
    # Initialize Detector
    print("Initializing Smile Detector...")
    detector = SmileDetector()
    
    # 2. Calibration
    print("Step 1: Calibration. Please look at the camera with a NEUTRAL face.")
    print("Capturing in 3 seconds...")
    time.sleep(1)
    try:
        frame = take_photo()
        baseline = detector.get_smile_score(frame)
        print(f"Baseline Score: {baseline:.3f}")
    except Exception as e:
        print(f"Camera failed: {e}. Using default baseline.")
        baseline = 0.05 # Default for 0-1 range

    # 3. Loop
    for r in range(rounds):
        clear_output(wait=True)
        print(f"--- Round {r+1}/{rounds} ---")
        
        # Pick Cluster
        cluster_id = bandit.select()
        
        # Pick Random Meme from that Cluster
        cluster_memes_list = [m for m in memes if m.cluster_id == cluster_id]
        if not cluster_memes_list:
            # Should not happen unless empty cluster
            meme = random.choice(memes)
        else:
            meme = random.choice(cluster_memes_list)
        
        # Display Meme
        print(f"Showing Cluster {cluster_id} (File: {os.path.basename(meme.path)})")
        display(Image(filename=meme.path))
        
        # Wait for reaction
        print("React now! Capturing in 2 seconds...")
        time.sleep(2.0) 
        
        # Capture Reaction
        try:
            frame = take_photo()
            score = detector.get_smile_score(frame)
            
            # Calculate Reward (Scaled for 0-1 range)
            raw_diff = score - baseline
            # Scale up by 10 to make rewards more significant for the bandit
            reward = max(0.0, raw_diff * 10.0)
            
            print(f"Smile Score: {score:.3f} | Baseline: {baseline:.3f} | Reward: {reward:.3f}")
            
            # Update Bandit for the CLUSTER
            bandit.update(cluster_id, reward)
            
            # Adapt baseline
            if reward < 0.1:
                baseline = 0.9 * baseline + 0.1 * score
                
        except Exception as e:
            print(f"Capture failed: {e}")
            
        time.sleep(1)

    # 4. Results
    clear_output(wait=True)
    print("--- Session Finished ---")
    print("Preferences Learned (by Cluster):")
    for i in range(n_clusters):
        print(f"Cluster {i}: Value={bandit.values[i]:.3f} | Count={bandit.counts[i]}")

# %% [code]
# Run the session
run_session(rounds=10)

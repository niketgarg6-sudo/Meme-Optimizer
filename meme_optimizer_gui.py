# Reinforcement Meme Optimizer (PyQt6 GUI Edition)
# Run this locally!
# pip install PyQt6 mediapipe opencv-python numpy matplotlib tensorflow scikit-learn

import sys
import os
import cv2
import time
import json
import random
import requests
import glob
import numpy as np
from dataclasses import dataclass
from typing import List

from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QPushButton, QProgressBar, 
                             QFrame, QTextEdit, QSpinBox, QCheckBox)
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QImage, QPixmap, QFont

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
# CORE LOGIC (Copied for Standalone)
# ==========================================
def download_model():
    url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    if not os.path.exists("face_landmarker.task"):
        print("Downloading Face Landmarker model...")
        r = requests.get(url)
        with open("face_landmarker.task", "wb") as f: f.write(r.content)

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
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.detector.detect(mp_image)
        if res.face_blendshapes:
            bs = res.face_blendshapes[0]
            sl = next((c.score for c in bs if c.category_name=='mouthSmileLeft'), 0.0)
            sr = next((c.score for c in bs if c.category_name=='mouthSmileRight'), 0.0)
            return (sl + sr) / 2.0
        return 0.0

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
        data = {"n_arms": self.n_arms, "counts": self.counts.tolist(), "values": self.values.tolist(), "total": self.total}
        with open(filename, 'w') as f: json.dump(data, f)

    @classmethod
    def load_from_json(cls, filename="meme_preferences.json"):
        if not os.path.exists(filename): return None
        with open(filename, 'r') as f: data = json.load(f)
        agent = cls(n_arms=data["n_arms"])
        agent.counts = np.array(data["counts"], dtype=np.int64)
        agent.values = np.array(data["values"], dtype=np.float64)
        agent.total = data["total"]
        return agent

@dataclass
class Meme:
    idx: int
    path: str
    cluster_id: int = -1

def load_memes():
    paths = [os.path.join("archive", "memes"), "memes"]
    files = []
    for p in paths:
        if os.path.exists(p):
            for e in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
                files.extend(glob.glob(os.path.join(p, e)))
            if files: break
    return [Meme(i, f) for i, f in enumerate(sorted(files))]

def cluster_memes(memes, n_clusters=5):
    if not memes: return 0
    if len(memes) < n_clusters: n_clusters = len(memes)
    
    print("Extracting features (MobileNetV2)...")
    base = MobileNetV2(weights='imagenet', include_top=False, pooling='avg')
    model = Model(inputs=base.input, outputs=base.output)
    
    feats = []
    for m in memes:
        try:
            img = kimage.load_img(m.path, target_size=(224, 224))
            x = preprocess_input(np.expand_dims(kimage.img_to_array(img), axis=0))
            feats.append(model.predict(x, verbose=0).flatten())
        except: feats.append(np.zeros(1280))
        
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(np.array(feats))
    for i, m in enumerate(memes): m.cluster_id = labels[i]
    return n_clusters

# ==========================================
# GUI THREADS
# ==========================================
class VideoThread(QThread):
    change_pixmap_signal = pyqtSignal(np.ndarray)

    def __init__(self):
        super().__init__()
        self._run_flag = True

    def run(self):
        cap = cv2.VideoCapture(0)
        while self._run_flag:
            ret, cv_img = cap.read()
            if ret:
                self.change_pixmap_signal.emit(cv_img)
            time.sleep(0.03)
        cap.release()

    def stop(self):
        self._run_flag = False
        self.wait()

# ==========================================
# MAIN WINDOW
# ==========================================
class MemeApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Meme Optimizer AI")
        self.setGeometry(100, 100, 1200, 800)
        self.setStyleSheet("background-color: #1e1e1e; color: #ffffff;")

        # Logic Init
        self.memes = load_memes()
        if not self.memes:
            print("No memes found! Please create 'memes' folder.")
            sys.exit()
            
        self.n_clusters = cluster_memes(self.memes)
        
        self.agent = UCB1.load_from_json()
        if not self.agent or self.agent.n_arms != self.n_clusters:
            self.agent = UCB1(n_arms=self.n_clusters)
            
        self.detector = SmileDetector()
        self.baseline = 0.05
        self.current_meme = None
        self.current_cluster = -1
        self.is_running = False
        self.round_timer = QTimer()
        self.round_timer.timeout.connect(self.game_loop_step)
        self.state = "IDLE" # IDLE, SHOW, CAPTURE, FEEDBACK
        self.state_time = 0
        self.rounds_played = 0
        self.max_rounds = 10

        self.init_ui()
        
        # Video
        self.thread = VideoThread()
        self.thread.change_pixmap_signal.connect(self.update_webcam)
        self.thread.start()
        self.last_frame = None

    def init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QVBoxLayout()
        
        # Header
        header = QLabel("Reinforcement Meme Optimizer")
        header.setFont(QFont("Arial", 24, QFont.Weight.Bold))
        header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(header)

        # Content Area (Horizontal)
        content_layout = QHBoxLayout()
        
        # Left: Meme
        self.meme_label = QLabel("Meme will appear here")
        self.meme_label.setFixedSize(600, 500)
        self.meme_label.setStyleSheet("border: 2px solid #444; background: #000;")
        self.meme_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        content_layout.addWidget(self.meme_label)
        
        # Right: Webcam + Stats
        right_layout = QVBoxLayout()
        
        self.webcam_label = QLabel("Webcam")
        self.webcam_label.setFixedSize(400, 300)
        self.webcam_label.setStyleSheet("border: 2px solid #444; background: #000;")
        right_layout.addWidget(self.webcam_label)
        
        self.stats_text = QTextEdit()
        self.stats_text.setReadOnly(True)
        self.stats_text.setStyleSheet("background: #222; font-family: Consolas;")
        right_layout.addWidget(self.stats_text)
        
        content_layout.addLayout(right_layout)
        layout.addLayout(content_layout)
        
        # Controls
        btn_layout = QHBoxLayout()
        
        # Round Control
        self.chk_infinite = QCheckBox("Infinite Rounds")
        self.chk_infinite.setChecked(False)
        self.chk_infinite.toggled.connect(self.toggle_infinite)
        btn_layout.addWidget(self.chk_infinite)
        
        self.spin_rounds = QSpinBox()
        self.spin_rounds.setRange(1, 1000)
        self.spin_rounds.setValue(10)
        self.spin_rounds.setPrefix("Rounds: ")
        self.spin_rounds.setStyleSheet("background: #333; padding: 5px;")
        btn_layout.addWidget(self.spin_rounds)
        
        self.btn_start = QPushButton("Start Session")
        self.btn_start.setStyleSheet("background: #28a745; padding: 10px; font-weight: bold;")
        self.btn_start.clicked.connect(self.toggle_session)
        btn_layout.addWidget(self.btn_start)
        
        self.btn_save = QPushButton("Save Agent")
        self.btn_save.setStyleSheet("background: #007bff; padding: 10px;")
        self.btn_save.clicked.connect(lambda: self.agent.save_to_json())
        btn_layout.addWidget(self.btn_save)
        
        layout.addLayout(btn_layout)
        main_widget.setLayout(layout)

    def toggle_infinite(self, checked):
        self.spin_rounds.setEnabled(not checked)

    @pyqtSlot(np.ndarray)
    def update_webcam(self, cv_img):
        self.last_frame = cv_img
        rgb_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_img.shape
        bytes_per_line = ch * w
        convert_to_Qt_format = QImage(rgb_img.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        p = convert_to_Qt_format.scaled(400, 300, Qt.AspectRatioMode.KeepAspectRatio)
        self.webcam_label.setPixmap(QPixmap.fromImage(p))

    def toggle_session(self):
        if not self.is_running:
            self.is_running = True
            self.rounds_played = 0
            self.max_rounds = self.spin_rounds.value()
            
            self.btn_start.setText("Stop Session")
            self.btn_start.setStyleSheet("background: #dc3545; padding: 10px; font-weight: bold;")
            self.chk_infinite.setEnabled(False)
            self.spin_rounds.setEnabled(False)
            
            self.start_round()
        else:
            self.stop_session()

    def stop_session(self):
        self.is_running = False
        self.btn_start.setText("Start Session")
        self.btn_start.setStyleSheet("background: #28a745; padding: 10px; font-weight: bold;")
        self.chk_infinite.setEnabled(True)
        self.spin_rounds.setEnabled(not self.chk_infinite.isChecked())
        self.round_timer.stop()
        self.log("--- Session Stopped ---")

    def log(self, text):
        self.stats_text.append(text)
        sb = self.stats_text.verticalScrollBar()
        sb.setValue(sb.maximum())

    def start_round(self):
        # Check limit
        if not self.chk_infinite.isChecked() and self.rounds_played >= self.max_rounds:
            self.log("Target rounds reached!")
            self.stop_session()
            return

        self.rounds_played += 1
        self.log(f"--- Round {self.rounds_played} ---")

        # Select Meme
        self.current_cluster = self.agent.select()
        cluster_memes = [m for m in self.memes if m.cluster_id == self.current_cluster]
        self.current_meme = random.choice(cluster_memes) if cluster_memes else random.choice(self.memes)
        
        # Display Meme
        pixmap = QPixmap(self.current_meme.path)
        self.meme_label.setPixmap(pixmap.scaled(600, 500, Qt.AspectRatioMode.KeepAspectRatio))
        
        self.log(f"Showing Cluster {self.current_cluster}...")
        self.state = "SHOW"
        self.state_time = 20 # 2 seconds (100ms ticks)
        self.round_timer.start(100)

    def game_loop_step(self):
        self.state_time -= 1
        
        if self.state == "SHOW":
            if self.state_time <= 0:
                self.state = "CAPTURE"
                self.log("Analyzing reaction...")
                
        elif self.state == "CAPTURE":
            if self.last_frame is not None:
                score = self.detector.get_smile_score(self.last_frame)
                reward = max(0.0, (score - self.baseline) * 10.0)
                
                # Update Agent
                self.agent.update(self.current_cluster, reward)
                
                # Update Baseline
                if reward < 0.1:
                    self.baseline = 0.9 * self.baseline + 0.1 * score
                
                self.log(f"-> Score: {score:.3f} | Reward: {reward:.3f}")
                self.state = "FEEDBACK"
                self.state_time = 10 # 1 second pause
            
        elif self.state == "FEEDBACK":
            if self.state_time <= 0:
                if self.is_running:
                    self.start_round()
                else:
                    self.round_timer.stop()

    def closeEvent(self, event):
        self.thread.stop()
        self.agent.save_to_json()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MemeApp()
    window.show()
    sys.exit(app.exec())

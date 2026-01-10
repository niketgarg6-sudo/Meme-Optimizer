# Reinforcement Meme Optimizer AI 🤖😂

> An AI that learns your sense of humor using your webcam and Reinforcement Learning.

![Project Banner](https://placehold.co/1200x400/222/FFF?text=Meme+Optimizer+AI)

## 📝 Overview

This project builds a "Sense of Humor" AI. It shows you memes, watches your facial reaction (smile) via webcam, and uses a **UCB1 Bandit Algorithm** to learn which types of memes you prefer. Over time, it optimizes the meme stream to make you laugh more!

## ✨ Features

*   **Real-Time Smile Detection**: Uses **MediaPipe Face Landmarker** with blendshapes for accurate, lag-free emotion detection.
*   **Auto-Clustering**: Uses **MobileNetV2** and **K-Means** to automatically group your memes into categories (e.g., "Cats", "Dark Humor") without manual labeling.
*   **Reinforcement Learning**: Implements the **UCB1** algorithm to balance exploration (trying new things) and exploitation (showing what you like).
*   **Three Versions**:
    *   ☁️ **Colab Edition**: Runs entirely in the cloud with a JavaScript webcam bridge.
    *   💻 **Local CLI**: Runs natively on your machine with OpenCV.
    *   🎨 **GUI Dashboard**: A full PyQt6 desktop app with live stats and controls.
*   **Save & Load**: Automatically saves your "Sense of Humor" profile so you can train over multiple sessions.

## 🚀 Installation

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/yourusername/meme-optimizer.git
    cd meme-optimizer
    ```

2.  **Install Dependencies**:
    ```bash
    pip install mediapipe opencv-python numpy matplotlib tensorflow scikit-learn PyQt6
    ```

3.  **Prepare Memes**:
    *   Create a folder named `memes` in the project directory.
    *   Put your `.jpg`, `.png`, or `.webp` meme images inside.
    *   *Note: The script will download sample memes if the folder is empty.*

## 🎮 Usage

### Option 1: GUI Dashboard (Recommended)
The best experience with a modern dark-mode interface.
```bash
python meme_optimizer_gui.py
```

### Option 2: Local CLI
A lightweight version that runs in your terminal with a pop-up window.
```bash
python meme_optimizer_local.py
```

### Option 3: Google Colab
1.  Upload `meme_optimizer_final.py` to Google Colab.
2.  Zip your `memes` folder into `archive.zip`.
3.  Run the script and upload `archive.zip` when prompted.

## 🧠 How It Works

1.  **Vision (The Eyes)**: 
    *   The AI scans your `memes` folder.
    *   It uses **MobileNetV2** to extract visual features from each image.
    *   It uses **K-Means** to cluster them into 5 distinct groups (Concepts).

2.  **Perception (The Face)**:
    *   It captures your face using **MediaPipe**.
    *   It analyzes facial blendshapes (`mouthSmileLeft`, `mouthSmileRight`) to calculate a **Smile Score** (0.0 to 1.0).

3.  **Learning (The Brain)**:
    *   The **UCB1 Agent** selects a cluster to show.
    *   If you smile, it gets a **Reward**.
    *   It updates its internal values to prioritize that cluster in the future.

## 📂 Project Structure

*   `meme_optimizer_gui.py`: Main desktop application (PyQt6).
*   `meme_optimizer_local.py`: CLI version for local execution.
*   `meme_optimizer_final.py`: Cloud-compatible version for Google Colab.
*   `create_zip.py`: Helper to package memes for Colab.
*   `face_landmarker.task`: MediaPipe model (downloaded automatically).
*   `meme_preferences.json`: Saved learning data (created after first run).

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you would like to change.

## 📜 License

[MIT](https://choosealicense.com/licenses/mit/)

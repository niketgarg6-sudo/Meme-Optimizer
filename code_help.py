import os
import time
import glob
import csv
import random
from dataclasses import dataclass
from typing import List, Dict, Tuple

import cv2
import numpy as np
import mediapipe as mp


# -----------------------------
# Utils: screen size + image fit
# -----------------------------
def get_screen_size_fallback() -> Tuple[int, int]:
    """
    Tries to get screen size in a cross-platform-ish way without extra deps.
    Falls back to 1280x720 if it can't.
    """
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        w = root.winfo_screenwidth()
        h = root.winfo_screenheight()
        root.destroy()
        return w, h
    except Exception:
        return 1280, 720


def letterbox_to_size(img: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """
    Resize image to fit inside (target_w, target_h) preserving aspect ratio,
    and pad remaining area (letterbox). Works for memes with different sizes.
    """
    if img is None:
        raise ValueError("Image is None (failed to load).")

    h, w = img.shape[:2]
    if w == 0 or h == 0:
        raise ValueError("Invalid image dimensions.")

    scale = min(target_w / w, target_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)  # black background
    x0 = (target_w - new_w) // 2
    y0 = (target_h - new_h) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas


# -----------------------------
# Meme loading + labeling
# -----------------------------
@dataclass
class Meme:
    idx: int
    path: str
    category: str


def infer_category_from_filename(path: str) -> str:
    name = os.path.basename(path).lower()
    if "wholesome" in name:
        return "wholesome"
    if "dark" in name:
        return "dark"
    return "unknown"


def load_memes(folder: str) -> List[Meme]:
    exts = (".jpg", ".jpeg", ".png", ".webp", "*.bmp")
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(folder, e)))
    files = sorted(files)

    if not files:
        raise FileNotFoundError(f"No images found in: {folder}")

    memes = []
    for i, f in enumerate(files):
        memes.append(Meme(idx=i, path=f, category=infer_category_from_filename(f)))
    return memes


# -----------------------------
# Bandit (UCB1): pick meme
# -----------------------------
class UCB1:
    def _init_(self, n_arms: int, c: float = 1.8):
        self.n_arms = n_arms
        self.c = c
        self.counts = np.zeros(n_arms, dtype=np.int64)
        self.values = np.zeros(n_arms, dtype=np.float64)
        self.total = 0

    def select(self) -> int:
        # force trying each arm at least once
        for a in range(self.n_arms):
            if self.counts[a] == 0:
                return a

        ucb = np.zeros(self.n_arms, dtype=np.float64)
        for a in range(self.n_arms):
            bonus = self.c * np.sqrt(np.log(self.total) / self.counts[a])
            ucb[a] = self.values[a] + bonus
        return int(np.argmax(ucb))

    def update(self, arm: int, reward: float):
        self.total += 1
        self.counts[arm] += 1
        n = self.counts[arm]
        # incremental mean
        self.values[arm] += (reward - self.values[arm]) / n


# -----------------------------
# Smile / reaction scoring
# -----------------------------
mp_face_mesh = mp.solutions.face_mesh

# FaceMesh landmark indices for mouth region (MediaPipe FaceMesh)
# We use: mouth corners + upper/lower lip midpoints
LM_LEFT_CORNER = 61
LM_RIGHT_CORNER = 291
LM_UPPER_LIP = 13
LM_LOWER_LIP = 14
LM_LEFT_CHEEK = 234
LM_RIGHT_CHEEK = 454


def _pt(lms, idx: int, w: int, h: int) -> np.ndarray:
    p = lms[idx]
    return np.array([p.x * w, p.y * h], dtype=np.float32)


def smile_score_from_landmarks(landmarks, frame_w: int, frame_h: int) -> float:
    """
    Heuristic smile score:
    - mouth_width / mouth_opening, normalized by face width proxy.
    Higher => likely smiling.
    """
    l = landmarks.landmark

    left = _pt(l, LM_LEFT_CORNER, frame_w, frame_h)
    right = _pt(l, LM_RIGHT_CORNER, frame_w, frame_h)
    upper = _pt(l, LM_UPPER_LIP, frame_w, frame_h)
    lower = _pt(l, LM_LOWER_LIP, frame_w, frame_h)

    cheek_l = _pt(l, LM_LEFT_CHEEK, frame_w, frame_h)
    cheek_r = _pt(l, LM_RIGHT_CHEEK, frame_w, frame_h)

    mouth_width = np.linalg.norm(right - left)
    mouth_open = np.linalg.norm(lower - upper) + 1e-6
    face_width = np.linalg.norm(cheek_r - cheek_l) + 1e-6

    # Normalize so distance to camera affects less
    width_norm = mouth_width / face_width
    open_norm = mouth_open / face_width

    # smiling tends to increase width_norm and not necessarily increase open_norm much
    score = width_norm / (open_norm + 0.02)

    # clamp to a reasonable range
    return float(np.clip(score, 0.0, 20.0))


def compute_reward(smile_scores: List[float], baseline: float) -> float:
    """
    Reward is how much smile exceeded baseline while meme was shown.
    Use robust stats: max and average of top-k.
    """
    if not smile_scores:
        return 0.0

    scores = np.array(smile_scores, dtype=np.float32)
    delta = scores - baseline

    # focus on positive reaction
    delta_pos = np.clip(delta, 0.0, None)

    # reward: average of top 20% + max bonus
    k = max(1, int(0.2 * len(delta_pos)))
    topk = np.sort(delta_pos)[-k:]
    reward = float(np.mean(topk) + 0.25 * np.max(delta_pos))

    # small clamp
    return float(np.clip(reward, 0.0, 10.0))


# -----------------------------
# Main loop
# -----------------------------
def main():
    memes = load_memes("memes")
    n = len(memes)
    bandit = UCB1(n_arms=n, c=1.8)

    screen_w, screen_h = get_screen_size_fallback()

    # webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (cv2.VideoCapture(0) failed).")

    # windows
    cv2.namedWindow("Meme", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Webcam (press q to quit)", cv2.WINDOW_NORMAL)

    # try fullscreen meme display
    try:
        cv2.setWindowProperty("Meme", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    except Exception:
        pass

    log_path = "session_log.csv"
    first_time = not os.path.exists(log_path)
    log_f = open(log_path, "a", newline="", encoding="utf-8")
    writer = csv.writer(log_f)
    if first_time:
        writer.writerow(["ts", "meme_idx", "filename", "category", "baseline", "reward"])

    print(f"Loaded {n} memes.")
    print("Controls: q to quit, space to skip current meme quickly.")

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh:

        # Baseline calibration (2 seconds)
        print("Calibrating baseline... look at camera with neutral face for ~2 seconds.")
        baseline_scores = []
        t0 = time.time()
        while time.time() - t0 < 2.0:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = face_mesh.process(rgb)

            if res.multi_face_landmarks:
                s = smile_score_from_landmarks(res.multi_face_landmarks[0], w, h)
                baseline_scores.append(s)

            cv2.imshow("Webcam (press q to quit)", frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                log_f.close()
                cap.release()
                cv2.destroyAllWindows()
                return

        baseline = float(np.median(baseline_scores)) if baseline_scores else 3.0
        print(f"Baseline smile score: {baseline:.3f}")

        # Interaction loop
        while True:
            arm = bandit.select()
            meme = memes[arm]

            img = cv2.imread(meme.path)
            if img is None:
                print(f"Failed to load image: {meme.path}. Skipping.")
                bandit.update(arm, 0.0)
                continue

            meme_frame = letterbox_to_size(img, screen_w, screen_h)
            cv2.imshow("Meme", meme_frame)

            # Show meme for fixed duration while collecting smile scores
            show_seconds = 3.0
            smile_scores = []
            start = time.time()

            while time.time() - start < show_seconds:
                ok, frame = cap.read()
                if not ok:
                    continue
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = face_mesh.process(rgb)

                if res.multi_face_landmarks:
                    s = smile_score_from_landmarks(res.multi_face_landmarks[0], w, h)
                    smile_scores.append(s)

                    # debug overlay
                    cv2.putText(frame, f"smile={s:.2f}  base={baseline:.2f}",
                                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                else:
                    cv2.putText(frame, "No face detected",
                                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                cv2.imshow("Webcam (press q to quit)", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    log_f.close()
                    cap.release()
                    cv2.destroyAllWindows()
                    return
                if key == ord(" "):  # skip
                    break

            reward = compute_reward(smile_scores, baseline)
            bandit.update(arm, reward)

            ts = int(time.time())
            writer.writerow([ts, meme.idx, os.path.basename(meme.path), meme.category, f"{baseline:.4f}", f"{reward:.4f}"])
            log_f.flush()

            print(f"Shown: {os.path.basename(meme.path)} | cat={meme.category} | reward={reward:.3f} | "
                  f"avg_est={bandit.values[arm]:.3f} | n={bandit.counts[arm]}")

            # slowly adapt baseline (prevents drift)
            # only update baseline if reaction was small (assume closer to neutral)
            if reward < 0.4 and smile_scores:
                baseline = 0.9 * baseline + 0.1 * float(np.median(smile_scores))

    # never reached
    # log_f.close()
    # cap.release()
    # cv2.destroyAllWindows()


if _name_ == "_main_":
    main()
import os
import numpy as np
import cv2
from tqdm import tqdm

VIDEOS_DIR = "E:/video_ai_project/videos"
CLIPS_DIR = "E:/video_ai_project/clips"

FRAMES_PER_CLIP = 32
IMG_SIZE = 112
STEP = 16  # fewer clips than before (reduces dataset size)

os.makedirs(CLIPS_DIR, exist_ok=True)

def extract_clips(video_path, class_name):
    cap = cv2.VideoCapture(video_path)
    frames = []

    # Read all frames
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
        frames.append(frame)

    cap.release()

    frames = np.array(frames)
    total = len(frames)

    if total < FRAMES_PER_CLIP:
        return

    # Make class folder
    class_folder = os.path.join(CLIPS_DIR, class_name)
    os.makedirs(class_folder, exist_ok=True)

    clip_num = 0

    # Sliding window
    for start in range(0, total - FRAMES_PER_CLIP + 1, STEP):
        clip = frames[start:start+FRAMES_PER_CLIP]
        out_path = os.path.join(class_folder, f"{os.path.basename(video_path)}_clip{clip_num}.npy")
        np.save(out_path, clip)
        clip_num += 1


# --- Process every video ---
for class_name in os.listdir(VIDEOS_DIR):
    class_path = os.path.join(VIDEOS_DIR, class_name)

    if not os.path.isdir(class_path):
        continue

    print(f"Processing {class_name}...")

    for video in tqdm(os.listdir(class_path)):
        if video.endswith((".mp4", ".avi")):
            extract_clips(os.path.join(class_path, video), class_name)

print("✔ Dataset prepared. Clips saved in /clips/")

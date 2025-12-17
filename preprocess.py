import os
import cv2
import numpy as np

# Path to your videos organized in subfolders
VIDEO_DIR = "E:/video_ai_project/videos"

# Folder to save extracted frames
OUT_DIR = "E:/video_ai_project/frames"
os.makedirs(OUT_DIR, exist_ok=True)

N_FRAMES = 16
TARGET_SIZE = (112, 112)

def extract_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        cap.release()
        return None

    # Pick N_FRAMES evenly spaced indices
    idxs = np.linspace(0, total - 1, N_FRAMES, dtype=int)

    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, TARGET_SIZE)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()

    # Pad with last frame if less than N_FRAMES
    while len(frames) < N_FRAMES:
        frames.append(frames[-1].copy())

    return np.array(frames, dtype=np.uint8)

# Process all videos in subfolders
for class_folder in os.listdir(VIDEO_DIR):
    class_path = os.path.join(VIDEO_DIR, class_folder)
    if not os.path.isdir(class_path):
        continue

    for file in os.listdir(class_path):
        if file.endswith((".mp4", ".avi")):
            print(f"Processing {class_folder}/{file}")
            video_path = os.path.join(class_path, file)
            frames = extract_frames(video_path)
            
            if frames is not None:
                out_name = f"{class_folder}__{file}.npy"
                out_path = os.path.join(OUT_DIR, out_name)
                np.save(out_path, frames)

print("Preprocessing DONE!")

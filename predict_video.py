import cv2
import numpy as np
import argparse
import tensorflow as tf
from keras.models import load_model

# CONFIG
FRAME_SIZE = 112
CLIP_LENGTH = 32
FRAME_STEP = 1   # Do NOT skip frames

MODEL_PATH = "E:/video_ai_project/video_model.h5"
LABELS = ["jogging", "running", "walking"]  # same order as training

def extract_clips(frames, clip_len=32):
    clips = []

    # Slide window over frames
    for start in range(0, len(frames) - clip_len + 1, clip_len // 2):
        clip = frames[start : start + clip_len]
        clips.append(clip)

    return np.array(clips)

def preprocess_frame(frame):
    frame = cv2.resize(frame, (FRAME_SIZE, FRAME_SIZE))
    frame = frame.astype("float32") / 255.0
    return frame

def load_video(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(preprocess_frame(frame))
    cap.release()
    return frames

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Path to input video")
    args = parser.parse_args()

    # Load model
    print("Loading model...")
    model = load_model(MODEL_PATH)

    # Load video frames
    frames = load_video(args.video)
    print("Total frames read:", len(frames))

    if len(frames) < CLIP_LENGTH:
        print("❌ Not enough frames for a single clip.")
        exit()

    # Extract clips
    clips = extract_clips(frames, CLIP_LENGTH)
    print("Total clips extracted:", len(clips))

    if len(clips) == 0:
        print("❌ Video too short or no clips extracted.")
        exit()

    # Predict each clip
    predictions = model.predict(clips)
    avg_prediction = np.mean(predictions, axis=0)

    final_label = LABELS[np.argmax(avg_prediction)]
    confidence = np.max(avg_prediction)

    print("\n🔮 FINAL PREDICTION:", final_label.upper())
    print("📊 Confidence:", round(confidence * 100, 2), "%")

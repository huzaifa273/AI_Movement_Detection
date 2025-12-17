import os
import numpy as np
from tensorflow.keras.utils import Sequence
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import TimeDistributed, Conv2D, MaxPooling2D, Flatten, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

CLIPS_DIR = "E:/video_ai_project/clips"
IMG_SIZE = 112
FRAMES_PER_CLIP = 32
BATCH_SIZE = 8

# Map classes automatically
classes = sorted(os.listdir(CLIPS_DIR))
class_to_id = {c: i for i, c in enumerate(classes)}

# -------- DATA GENERATOR ----------
class VideoGenerator(Sequence):
    def __init__(self, clips, batch_size=8):
        self.clips = clips
        self.batch_size = batch_size

    def __len__(self):
        return len(self.clips) // self.batch_size

    def __getitem__(self, idx):
        batch = self.clips[idx*self.batch_size : (idx+1)*self.batch_size]

        X = []
        y = []

        for path, label in batch:
            clip = np.load(path).astype("float32") / 255.0
            X.append(clip)
            y.append(label)

        return np.array(X), np.array(y)


# --------- Load dataset paths ----------
all_clips = []

for class_name in classes:
    folder = os.path.join(CLIPS_DIR, class_name)

    for file in os.listdir(folder):
        if file.endswith(".npy"):
            all_clips.append((os.path.join(folder, file), class_to_id[class_name]))


# Shuffle
np.random.shuffle(all_clips)

# Train/test split
split = int(len(all_clips) * 0.8)

train_clips = all_clips[:split]
test_clips  = all_clips[split:]

train_gen = VideoGenerator(train_clips, BATCH_SIZE)
test_gen  = VideoGenerator(test_clips, BATCH_SIZE)

print("Train clips:", len(train_clips))
print("Test clips:", len(test_clips))


# ------------- MODEL --------------

model = Sequential([
    TimeDistributed(Conv2D(32, (3,3), activation='relu'),
                    input_shape=(FRAMES_PER_CLIP, IMG_SIZE, IMG_SIZE, 3)),
    TimeDistributed(MaxPooling2D((2,2))),
    TimeDistributed(Conv2D(64, (3,3), activation='relu')),
    TimeDistributed(MaxPooling2D((2,2))),
    TimeDistributed(Flatten()),
    LSTM(64),
    Dropout(0.5),
    Dense(len(classes), activation='softmax')
])

model.compile(loss="sparse_categorical_crossentropy",
              optimizer=Adam(1e-4),
              metrics=["accuracy"])

# ---------- Train --------------
model.fit(train_gen, validation_data=test_gen, epochs=10)

# Save model
model.save("E:/video_ai_project/video_model.h5")
print("✔ Model saved.")

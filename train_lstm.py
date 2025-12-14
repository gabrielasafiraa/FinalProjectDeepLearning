print("🔥 train_lstm.py STARTED")

import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Masking
from tensorflow.keras.utils import to_categorical

# ===== Path Absolute =====
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

NUM_CLASSES = 9
SEQUENCE_LENGTH = 30  # bisa sesuaikan
IMAGE_SIZE = (64, 64)  # resize gambar

X, y = [], []

for label in range(NUM_CLASSES):
    class_dir = os.path.join(DATA_DIR, str(label))
    if not os.path.exists(class_dir):
        print(f"⚠️ Folder {class_dir} tidak ditemukan!")
        continue

    for file in os.listdir(class_dir):
        file_path = os.path.join(class_dir, file)
        try:
            # Baca gambar
            img = cv2.imread(file_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, IMAGE_SIZE)

            # Flatten atau reshape sesuai input LSTM
            seq = img.flatten()  # hasil shape: (64*64*3,)
            # Bisa reshape nanti jika model ingin (SEQUENCE_LENGTH, features)
            # Contoh: seq = seq.reshape(SEQUENCE_LENGTH, 42)

            X.append(seq)
            y.append(label)
        except Exception as e:
            print(f"❌ Gagal membaca file {file_path}: {e}")

# Konversi ke numpy array
X = np.array(X)
y = to_categorical(y, NUM_CLASSES)

print("X shape:", X.shape)
print("y shape:", y.shape)

# ===== Model LSTM =====
model = Sequential([
    Masking(mask_value=0.0, input_shape=(X.shape[1],)),  # X.shape[1] sesuai flattened
    Dense(128, activation='relu'),  # karena input 1D, pakai Dense dulu sebelum LSTM
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(NUM_CLASSES, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ===== Training =====
model.fit(X, y, epochs=30, batch_size=16)

# ===== Save model =====
model.save("hand_lstm.keras")
print("✅ Model saved as hand_lstm.keras")

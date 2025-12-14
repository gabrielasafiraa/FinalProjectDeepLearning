import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
from collections import deque

# ===== Load model =====
model = load_model("hand_lstm.keras")  # ganti sesuai nama modelmu
NUM_CLASSES = 9
SEQUENCE_LENGTH = 30
labels_dict = {0:'A',1:'B',2:'C',3:'1',4:'2',5:'3',6:'Saya',7:'Rumah',8:'Siang'}

# ===== Mediapipe hands =====
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1)

# ===== Webcam setup =====
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("❌ Webcam tidak ditemukan!")
    exit()

sequence = deque(maxlen=SEQUENCE_LENGTH)  # simpan 30 frame terakhir
print("✅ Webcam found at index 0")
print("🚀 Webcam inference started... Press 'q' to stop")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    # Flip & RGB
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    # Ambil hand landmarks
    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        landmarks = []
        for lm in hand.landmark:
            landmarks.extend([lm.x, lm.y])  # ambil x dan y saja

        sequence.append(landmarks)

        # Prediksi hanya jika sequence penuh
        if len(sequence) == SEQUENCE_LENGTH:
            input_data = np.expand_dims(sequence, axis=0)  # shape: (1, 30, 42)
            pred = model.predict(input_data, verbose=0)
            class_id = np.argmax(pred)
            prob = pred[0][class_id]

            # Tampilkan label di frame
            cv2.putText(frame,
                        f"{labels_dict[class_id]} ({prob:.2f})",
                        (40, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        2,
                        (0, 255, 255),  # kuning
                        3)
    else:
        sequence.clear()  # kosongkan jika tangan hilang

    # Tampilkan webcam
    cv2.imshow("Gesture Recognition", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        print("🛑 Webcam stopped")
        break

cap.release()
cv2.destroyAllWindows()

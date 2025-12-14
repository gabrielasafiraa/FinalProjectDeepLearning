import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import time

# ---------------------------
# Inisialisasi session state
# ---------------------------
if "run_webcam" not in st.session_state:
    st.session_state.run_webcam = False
if "frame_index" not in st.session_state:
    st.session_state.frame_index = 0
if "gesture_history" not in st.session_state:
    st.session_state.gesture_history = []

# Load model
if "model_loaded" not in st.session_state:
    try:
        st.session_state.model = load_model("hand_lstm.keras")
        st.session_state.model_loaded = True
    except:
        st.warning("Model Keras tidak ditemukan!")
        st.session_state.model_loaded = False

# ---------------------------
# Fungsi tombol Start/Stop
# ---------------------------
def start_webcam():
    st.session_state.run_webcam = True
    st.session_state.frame_index += 1

def stop_webcam():
    st.session_state.run_webcam = False

# ---------------------------
# Sidebar menu
# ---------------------------
st.sidebar.title("Menu Kontrol")
st.sidebar.markdown("**Gestures Detection Controls**")
st.sidebar.button("Start Webcam", on_click=start_webcam)
st.sidebar.button("Stop Webcam", on_click=stop_webcam)

fps = st.sidebar.slider("FPS", 5, 60, 30)

# Pilihan tema / warna (optional)
theme = st.sidebar.selectbox("Pilih Tema", ["Default", "Dark", "Light Blue"])

# ---------------------------
# Layout Utama
# ---------------------------
st.markdown(f"<h1 style='text-align:center;color:green;'>Gesture Detection App</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;color:gray;'>Realtime gesture recognition dengan webcam</p>", unsafe_allow_html=True)

col1, col2 = st.columns([2,1])
with col1:
    st.subheader("Webcam Feed")
    FRAME_WINDOW = st.image([])
with col2:
    st.subheader("Gesture History")
    if st.session_state.gesture_history:
        st.table(st.session_state.gesture_history[-10:])  # 10 gesture terakhir
    else:
        st.write("Belum ada gesture terdeteksi")

# ---------------------------
# Webcam loop
# ---------------------------
if st.session_state.run_webcam:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Tidak bisa membuka webcam")
    else:
        while st.session_state.run_webcam:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Preprocess untuk model
            if st.session_state.model_loaded:
                frame_input = cv2.resize(frame_rgb, (64, 64))
                frame_input = frame_input / 255.0
                frame_input = frame_input.reshape(1, -1)

                # Prediksi gesture
                pred = st.session_state.model.predict(frame_input)
                gesture_class = int(np.argmax(pred))

                # Tambahkan ke history
                st.session_state.gesture_history.append(gesture_class)

                # Overlay prediksi
                cv2.putText(frame_rgb, f"Gesture: {gesture_class}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # Update frame di Streamlit
            FRAME_WINDOW.image(frame_rgb)

            # Batasi FPS
            time.sleep(1/fps)
    cap.release()
else:
    st.info("Tekan tombol Start Webcam di sidebar untuk memulai")

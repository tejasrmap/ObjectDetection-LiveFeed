import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
import time

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Live Object Detection",
    page_icon="🎥",
    layout="wide"
)

st.title("🎥 Live Object Detection (YOLOv8)")
st.markdown("---")

# ---------------- SESSION STATE ----------------
if "model" not in st.session_state:
    st.session_state.model = None

if "run" not in st.session_state:
    st.session_state.run = False


# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")


# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.header("⚙️ Controls")

    if st.button("🚀 Load YOLOv8 Model", use_container_width=True):
        with st.spinner("Loading model..."):
            st.session_state.model = load_model()
            st.success("✅ Model Loaded")

    confidence = st.slider(
        "Confidence Threshold",
        0.1, 1.0, 0.25, 0.05
    )

    st.markdown("---")

    if st.button("▶ Start Camera", use_container_width=True):
        st.session_state.run = True

    if st.button("⏹ Stop Camera", use_container_width=True):
        st.session_state.run = False


# ---------------- MAIN AREA ----------------
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📷 Live Camera Feed")
    frame_placeholder = st.empty()

with col2:
    st.subheader("📊 Detection Info")
    info_placeholder = st.empty()


# ---------------- CAMERA LOOP ----------------
if st.session_state.run and st.session_state.model is not None:
    cap = cv2.VideoCapture(0)  # 0 = default webcam

    if not cap.isOpened():
        st.error("❌ Cannot access camera")
    else:
        while st.session_state.run:
            ret, frame = cap.read()
            if not ret:
                st.warning("⚠️ Failed to read frame")
                break

            # Run YOLO
            results = st.session_state.model(
                frame,
                conf=confidence,
                verbose=False
            )

            # Draw detections
            annotated_frame = results[0].plot()

            # Convert BGR → RGB
            annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

            # Show frame
            frame_placeholder.image(
                annotated_frame,
                channels="RGB",
                use_column_width=True
            )

            # Detection details
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                info_text = f"✅ Objects Detected: **{len(boxes)}**\n\n"
                for cls, conf in zip(boxes.cls, boxes.conf):
                    name = st.session_state.model.names[int(cls)]
                    info_text += f"- {name}: {conf:.2%}\n"
                info_placeholder.markdown(info_text)
            else:
                info_placeholder.warning("No objects detected")

            time.sleep(0.03)  # smooth FPS

        cap.release()
        cv2.destroyAllWindows()

elif st.session_state.model is None:
    st.warning("⚠️ Load the model from sidebar to start")

else:
    st.info("▶ Click **Start Camera** to begin live detection")


# ---------------- FOOTER ----------------
st.markdown("---")
st.caption("⚡ Real-time Object Detection using YOLOv8 & Streamlit")


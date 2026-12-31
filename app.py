import os
import time
from datetime import datetime
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from ultralytics import YOLO
import streamlit as st

try:
    import cv2
    HAS_CV2 = hasattr(cv2, "VideoCapture")
except Exception:
    HAS_CV2 = False

MODEL_PATH = "models/best_yolov8n.pt"
OUTPUT_DIR = "outputs"

UI_LABEL_MAP = {
    "with_mask": "with_mask",
    "without_mask": "without_mask",
    "mask_weared_incorrect": "incorrect",
    "mask_worn_incorrectly": "incorrect",
    "incorrect": "incorrect",
}

HEX_COLORS = {
    "with_mask": "#22c55e",      # Green
    "incorrect": "#f59e0b",      # Amber
    "without_mask": "#ef4444",   # Red
}

st.set_page_config(
    page_title="Face Mask Compliance Monitor",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #0b0f14; color: #f1f5f9; }
    .block-container { padding-top: 3.1rem; padding-bottom: 1.5rem; max-width: 1320px; }
    .header-row {
        display: flex; justify-content: space-between; align-items: center;
        margin-bottom: 16px; flex-wrap: wrap; gap: 10px;
    }
    .header-title { font-size: 1.55rem; font-weight: 700; color: #f8fafc; margin: 0; }
    .pill-group { display: flex; gap: 8px; flex-wrap: wrap; }
    .status-pill {
        background: #11161d; border: 1px solid #222c38; color: #cbd5e1;
        padding: 6px 14px; border-radius: 999px; font-size: 0.82rem; font-weight: 500;
    }
    .counter-card {
        background: #151c24; border: 1px solid #222c38; border-radius: 10px;
        padding: 14px 6px; text-align: center;
    }
    .counter-val { font-size: 1.7rem; font-weight: 700; line-height: 1.2; }
    .counter-lbl { font-size: 0.76rem; color: #8b9bb0; margin-top: 4px; }
    .det-row {
        background: #151c24; border: 1px solid #222c38; border-radius: 10px;
        padding: 10px 14px; margin-bottom: 8px;
        display: flex; justify-content: space-between; align-items: center;
    }
    .badge {
        font-size: 0.78rem; font-weight: 600; padding: 3px 11px; border-radius: 999px;
    }
    .det-conf { font-size: 0.88rem; font-weight: 600; color: #e2e8f0; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_yolo_model():
    if os.path.exists(MODEL_PATH):
        return YOLO(MODEL_PATH)
    return None


def open_camera():
    """Find a working RGB webcam across Windows backends (MSMF first, then DSHOW) and indices."""
    backends = []
    if os.name == "nt":
        if hasattr(cv2, "CAP_MSMF"):
            backends.append(cv2.CAP_MSMF)
        if hasattr(cv2, "CAP_DSHOW"):
            backends.append(cv2.CAP_DSHOW)
    backends.append(cv2.CAP_ANY)

    for backend in backends:
        for idx in (0, 1, 2):
            cap = cv2.VideoCapture(idx, backend)
            if not cap.isOpened():
                cap.release()
                continue

            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            valid_frame = False
            for _ in range(10):
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0 and float(np.mean(frame)) > 2.0:
                    valid_frame = True
                    break
                time.sleep(0.03)

            if valid_frame:
                return cap
            cap.release()

    return None


def detect_faces(pil_img, yolo_model):
    t0 = time.perf_counter()
    results = yolo_model.predict(pil_img, conf=0.15, verbose=False)
    detections = []

    if results and len(results) > 0:
        res = results[0]
        names = res.names
        for box_data in res.boxes:
            x1, y1, x2, y2 = [int(v) for v in box_data.xyxy[0].tolist()]
            conf = float(box_data.conf[0].item())
            cls_id = int(box_data.cls[0].item())
            raw_cls = names[cls_id]
            label = UI_LABEL_MAP.get(raw_cls, raw_cls)
            detections.append({"box": (x1, y1, x2, y2), "label": label, "confidence": conf})

    detections.sort(key=lambda d: d["confidence"], reverse=True)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return detections, latency_ms


def annotate_pil_image(pil_img, detections, conf_thresh, show_labels):
    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    w, _ = canvas.size
    filtered = [d for d in detections if d["confidence"] >= conf_thresh]

    font_size = max(13, min(22, w // 45))
    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:
        font = ImageFont.load_default()

    box_width = max(2, min(4, w // 260))

    for det in filtered:
        x1, y1, x2, y2 = det["box"]
        color = HEX_COLORS.get(det["label"], "#3b82f6")
        draw.rectangle([x1, y1, x2, y2], outline=color, width=box_width)

        if show_labels:
            pct = int(round(det["confidence"] * 100))
            text = f"{det['label']} {pct}%"
            bbox = draw.textbbox((0, 0), text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            pad_x, pad_y = 6, 4
            ly = max(y1 - th - pad_y * 2, 0)

            draw.rectangle([x1, ly, x1 + tw + pad_x * 2, ly + th + pad_y * 2], fill=color)
            draw.text((x1 + pad_x, ly + pad_y - 1), text, fill="#ffffff", font=font)

    return canvas, filtered


def render_sidebar_telemetry(container, filtered, total_detected):
    n_mask = sum(1 for d in filtered if d["label"] == "with_mask")
    n_inc = sum(1 for d in filtered if d["label"] == "incorrect")
    n_no = sum(1 for d in filtered if d["label"] == "without_mask")

    rows_html = ""
    for det in filtered:
        lbl = det["label"]
        clr = HEX_COLORS.get(lbl, "#3b82f6")
        pct = f"{det['confidence'] * 100:.1f}%"
        rows_html += f"""
        <div class="det-row">
            <span class="badge" style="color:{clr}; background:{clr}22; border:1px solid {clr}55;">{lbl}</span>
            <span class="det-conf">{pct}</span>
        </div>
        """

    if not rows_html:
        if total_detected > 0:
            rows_html = f'<div style="color:#f59e0b; font-size:0.86rem; padding:12px 4px;">{total_detected} face(s) detected below threshold. Lower the Conf slider.</div>'
        else:
            rows_html = '<div style="color:#8b9bb0; font-size:0.86rem; padding:12px 4px;">No faces detected in frame.</div>'

    container.markdown(
        f"""
        <div style="display:grid; grid-template-columns:repeat(3, 1fr); gap:8px; margin-bottom:14px;">
            <div class="counter-card">
                <div class="counter-val" style="color:#22c55e;">{n_mask}</div>
                <div class="counter-lbl">with_mask</div>
            </div>
            <div class="counter-card">
                <div class="counter-val" style="color:#f59e0b;">{n_inc}</div>
                <div class="counter-lbl">incorrect</div>
            </div>
            <div class="counter-card">
                <div class="counter-val" style="color:#ef4444;">{n_no}</div>
                <div class="counter-lbl">without_mask</div>
            </div>
        </div>
        {rows_html}
        """,
        unsafe_allow_html=True,
    )


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    yolo_model = load_yolo_model()

    if "webcam_active" not in st.session_state:
        st.session_state.webcam_active = False
    if "last_webcam_img" not in st.session_state:
        st.session_state.last_webcam_img = None

    header_placeholder = st.empty()

    c1, c2, c3, c4, c5, c6 = st.columns([1.4, 1.1, 1.1, 1.8, 0.8, 0.8])
    with c1:
        mode = st.radio("Mode", ["Upload Image", "Live Webcam"], horizontal=True, label_visibility="collapsed")
    with c2:
        start_btn = st.button("Start Webcam", type="primary", use_container_width=True)
    with c3:
        stop_btn = st.button("Stop Webcam", use_container_width=True)
    with c4:
        conf_thresh = st.slider("Conf", 0.10, 0.95, 0.50, 0.05)
    with c5:
        mirror = st.checkbox("Mirror", value=True)
    with c6:
        show_labels = st.checkbox("Labels", value=True)

    if start_btn:
        st.session_state.webcam_active = True
    if stop_btn or mode == "Upload Image":
        st.session_state.webcam_active = False

    def update_header(active_mode, latency_ms):
        fps = 1000.0 / max(latency_ms, 1.0) if latency_ms > 0 else 0.0
        header_placeholder.markdown(
            f"""
            <div class="header-row">
                <h1 class="header-title">Face Mask Compliance Monitor</h1>
                <div class="pill-group">
                    <span class="status-pill">Mode: {active_mode}</span>
                    <span class="status-pill">FPS: {fps:.1f} ({int(latency_ms)}ms)</span>
                    <span class="status-pill">Conf: {conf_thresh:.2f}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    update_header(mode, 0.0)

    if yolo_model is None:
        st.error("Trained model `models/best_yolov8n.pt` nahi mila. Pehle terminal mein `python train_yolo.py` run karein.")
        return

    left_col, right_col = st.columns([1.55, 1.05], gap="medium")
    with left_col:
        frame_placeholder = st.empty()
    with right_col:
        telemetry_placeholder = st.empty()

    # Mode 1: Static Image Upload
    if mode == "Upload Image":
        uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")
        if uploaded is not None:
            pil_img = Image.open(uploaded).convert("RGB")
            detections, latency_ms = detect_faces(pil_img, yolo_model)
            annotated_pil, filtered = annotate_pil_image(pil_img, detections, conf_thresh, show_labels)

            update_header("Upload", latency_ms)
            frame_placeholder.image(annotated_pil, use_container_width=True)
            render_sidebar_telemetry(telemetry_placeholder, filtered, len(detections))

            if st.button("Save Snapshot to outputs/"):
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                out_path = os.path.join(OUTPUT_DIR, f"snapshot_yolo_{ts}.png")
                annotated_pil.save(out_path)
                st.success(f"Snapshot saved: {out_path}")
        else:
            render_sidebar_telemetry(telemetry_placeholder, [], 0)
            frame_placeholder.info("Upload an image above or switch to 'Live Webcam' and click 'Start Webcam'.")

    # Mode 2: Live Webcam Stream
    else:
        if st.session_state.last_webcam_img is not None:
            if st.button("Save Last Webcam Snapshot to outputs/"):
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                out_path = os.path.join(OUTPUT_DIR, f"webcam_yolo_{ts}.png")
                st.session_state.last_webcam_img.save(out_path)
                st.success(f"Snapshot saved: {out_path}")

        if not st.session_state.webcam_active:
            if st.session_state.last_webcam_img is not None:
                frame_placeholder.image(st.session_state.last_webcam_img, use_container_width=True)
            else:
                render_sidebar_telemetry(telemetry_placeholder, [], 0)
                frame_placeholder.info("Select 'Live Webcam' and click 'Start Webcam' to start camera.")
            return

        if not HAS_CV2:
            st.error("OpenCV missing. Run: python -m pip install --force-reinstall opencv-python")
            st.session_state.webcam_active = False
            return

        cap = open_camera()
        if cap is None or not cap.isOpened():
            st.error("Working webcam frame nahi mila. Check karein ki laptop ka camera privacy shutter open hai aur kisi aur app mein camera open nahi hai.")
            st.session_state.webcam_active = False
            return

        try:
            failed_reads = 0
            while st.session_state.webcam_active:
                ret, frame = cap.read()
                if not ret or frame is None or frame.size == 0:
                    failed_reads += 1
                    if failed_reads > 15:
                        st.warning("Camera stream disconnect ho gaya. Dobara 'Start Webcam' dabayein.")
                        break
                    time.sleep(0.03)
                    continue

                failed_reads = 0
                pil_frame = Image.fromarray(frame[:, :, ::-1])
                if mirror:
                    pil_frame = ImageOps.mirror(pil_frame)

                detections, latency_ms = detect_faces(pil_frame, yolo_model)
                annotated_pil, filtered = annotate_pil_image(pil_frame, detections, conf_thresh, show_labels)
                st.session_state.last_webcam_img = annotated_pil

                update_header("Webcam", latency_ms)
                frame_placeholder.image(annotated_pil, use_container_width=True)
                render_sidebar_telemetry(telemetry_placeholder, filtered, len(detections))

                time.sleep(0.01)
        finally:
            cap.release()


if __name__ == "__main__":
    main()
# END OF FILE
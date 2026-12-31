# Face Mask Compliance Monitor (YOLOv8n + Streamlit)

A real-time deep learning web application built with **Ultralytics YOLOv8n** and **Streamlit** to detect and monitor face mask compliance across static images and live webcam streams.

## Key Features
- **Single-Stage Real-Time Detection:** Uses fine-tuned **YOLOv8n (Nano)** to locate faces and classify compliance in a single forward pass.
- **3-Class Classification:** Detects `with_mask`, `without_mask`, and `incorrect` (`mask_weared_incorrect`) with color-coded bounding boxes and confidence scores.
- **Dual Inference Modes:** Supports both **Upload Image** and **Live Webcam** streaming with real-time **FPS** and **latency (ms)** telemetry.
- **Interactive Controls:** Live confidence threshold slider, mirror flip toggle, bounding box label toggle, and one-click snapshot export to `outputs/`.

## Dataset Summary
Annotated face mask dataset converted from Pascal VOC XML to normalized YOLO format and split in a **70% Train / 15% Validation / 15% Test** ratio:

| Split | `with_mask` | `without_mask` | `incorrect` | Total Faces |
| :--- | :---: | :---: | :---: | :---: |
| **Train (70%)** | 1,825 | 353 | 71 | **2,249** |
| **Validation (15%)** | 389 | 95 | 21 | **505** |
| **Test (15%)** | 407 | 61 | 16 | **484** |
| **Total** | **2,621** | **509** | **108** | **3,238** |

## Project Structure
```text
├── prepare_yolo_dataset.py   # Converts Pascal VOC XML annotations to YOLO format & data.yaml
├── train_yolo.py             # Fine-tunes YOLOv8n and evaluates test set metrics
├── app.py                    # Streamlit real-time compliance monitoring dashboard
├── models/
│   └── best_yolov8n.pt       # Trained YOLOv8n weights
├── outputs/                  # Saved detection snapshots and confusion matrix
└── requirements.txt          # Python dependencies

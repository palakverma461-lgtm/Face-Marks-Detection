import os
import shutil
import torch
from ultralytics import YOLO

DATA_YAML = os.path.abspath("yolo_dataset/data.yaml")
MODEL_DIR = "models"
OUTPUT_DIR = "outputs"


def train_yolov8():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Training YOLOv8n on device: {device}")

    model = YOLO("yolov8n.pt")

    train_results = model.train(
        data=DATA_YAML,
        epochs=20,
        imgsz=640,
        batch=16,
        device=device,
        workers=0,
        project=os.path.abspath("runs/detect"),
        name="mask_yolov8n",
        exist_ok=True,
    )

    save_dir = str(train_results.save_dir)
    best_weights = os.path.join(save_dir, "weights", "best.pt")
    target_weights = os.path.join(MODEL_DIR, "best_yolov8n.pt")

    if os.path.exists(best_weights):
        shutil.copy2(best_weights, target_weights)
        print(f"\nSaved trained YOLO model to: {target_weights}")
    else:
        raise FileNotFoundError(f"Could not find trained weights at {best_weights}")

    # Evaluate on held-out test set
    best_model = YOLO(target_weights)
    metrics = best_model.val(data=DATA_YAML, split="test", device=device, workers=0)

    print("\n--- YOLOv8n Test Set Metrics ---")
    print(f"mAP@50:      {metrics.box.map50:.4f}")
    print(f"mAP@50-95:   {metrics.box.map:.4f}")
    print(f"Precision:   {metrics.box.mp:.4f}")
    print(f"Recall:      {metrics.box.mr:.4f}")

    cm_src = os.path.join(save_dir, "confusion_matrix.png")
    if os.path.exists(cm_src):
        shutil.copy2(cm_src, os.path.join(OUTPUT_DIR, "yolo_confusion_matrix.png"))


if __name__ == "__main__":
    train_yolov8()
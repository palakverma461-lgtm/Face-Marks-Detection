import os
import glob
import random
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict
from PIL import Image

CLASS_TO_ID = {
    "with_mask": 0,
    "without_mask": 1,
    "mask_weared_incorrect": 2,
    "mask_worn_incorrectly": 2,
}

CLASS_NAMES = ["with_mask", "without_mask", "incorrect"]
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42


def prepare_yolo_data(raw_dir=".", out_dir="yolo_dataset"):
    ann_dir = os.path.join(raw_dir, "annotations")
    img_dir = os.path.join(raw_dir, "images")

    xml_files = sorted(glob.glob(os.path.join(ann_dir, "*.xml")))
    if not xml_files:
        raise FileNotFoundError(f"No XML files found in {ann_dir}")

    # Ignore OneDrive folder-lock errors during cleanup
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir, ignore_errors=True)

    for split in SPLITS:
        os.makedirs(os.path.join(out_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "labels", split), exist_ok=True)

    random.seed(SEED)
    random.shuffle(xml_files)

    n_total = len(xml_files)
    n_train = int(n_total * SPLITS["train"])
    n_val = int(n_total * SPLITS["val"])

    split_map = {
        "train": xml_files[:n_train],
        "val": xml_files[n_train:n_train + n_val],
        "test": xml_files[n_train + n_val:],
    }

    counts = defaultdict(lambda: defaultdict(int))

    for split, files in split_map.items():
        for xml_path in files:
            tree = ET.parse(xml_path)
            root = tree.getroot()

            stem = os.path.splitext(os.path.basename(xml_path))[0]
            filename = root.find("filename").text
            img_path = os.path.join(img_dir, filename)
            if not os.path.exists(img_path):
                matches = glob.glob(os.path.join(img_dir, f"{stem}.*"))
                if not matches:
                    continue
                img_path = matches[0]

            with Image.open(img_path) as im:
                rgb_im = im.convert("RGB")
                w, h = rgb_im.size
                dst_img_path = os.path.join(out_dir, "images", split, f"{stem}.jpg")
                rgb_im.save(dst_img_path, format="JPEG", quality=95)

            yolo_lines = []
            for obj in root.findall("object"):
                raw_label = obj.find("name").text.strip()
                if raw_label not in CLASS_TO_ID:
                    continue
                cls_id = CLASS_TO_ID[raw_label]

                bndbox = obj.find("bndbox")
                xmin = float(bndbox.find("xmin").text)
                ymin = float(bndbox.find("ymin").text)
                xmax = float(bndbox.find("xmax").text)
                ymax = float(bndbox.find("ymax").text)

                x_center = max(0.0, min(1.0, ((xmin + xmax) / 2.0) / w))
                y_center = max(0.0, min(1.0, ((ymin + ymax) / 2.0) / h))
                box_w = max(0.0, min(1.0, (xmax - xmin) / w))
                box_h = max(0.0, min(1.0, (ymax - ymin) / h))

                if box_w <= 0 or box_h <= 0:
                    continue

                yolo_lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}")
                counts[split][CLASS_NAMES[cls_id]] += 1

            label_path = os.path.join(out_dir, "labels", split, f"{stem}.txt")
            with open(label_path, "w") as f:
                f.write("\n".join(yolo_lines))

    abs_out = os.path.abspath(out_dir).replace("\\", "/")
    yaml_content = (
        f"path: {abs_out}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: {CLASS_NAMES}\n"
    )
    with open(os.path.join(out_dir, "data.yaml"), "w") as f:
        f.write(yaml_content)

    print("YOLO Dataset Summary:")
    print(f"{'Split':<10} | {'with_mask':<12} | {'without_mask':<14} | {'incorrect':<12}")
    print("-" * 56)
    for split in ["train", "val", "test"]:
        c = counts[split]
        print(f"{split:<10} | {c['with_mask']:<12} | {c['without_mask']:<14} | {c['incorrect']:<12}")
    print(f"\nSaved data.yaml at: {os.path.join(out_dir, 'data.yaml')}")


if __name__ == "__main__":
    prepare_yolo_data()
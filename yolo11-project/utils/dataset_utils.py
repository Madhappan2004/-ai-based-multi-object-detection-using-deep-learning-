"""
Dataset Preparation Utilities for YOLO11l Training
Handles COCO, VOC, and custom dataset conversion to YOLO format.
"""

import os
import json
import shutil
import random
import xml.etree.ElementTree as ET
from pathlib import Path
import yaml
import cv2
import numpy as np
from tqdm import tqdm


def create_yolo_structure(base_dir: str) -> dict:
    """
    Create YOLO-compatible dataset directory structure.
    Returns dict of created paths.
    """
    dirs = {
        "train_images": f"{base_dir}/images/train",
        "val_images": f"{base_dir}/images/val",
        "test_images": f"{base_dir}/images/test",
        "train_labels": f"{base_dir}/labels/train",
        "val_labels": f"{base_dir}/labels/val",
        "test_labels": f"{base_dir}/labels/test",
    }
    for path in dirs.values():
        Path(path).mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Dataset structure created at: {base_dir}")
    return dirs


def split_dataset(images_dir: str, labels_dir: str, output_dir: str,
                  train_ratio: float = 0.7, val_ratio: float = 0.2, seed: int = 42):
    """
    Split a flat dataset into train/val/test splits.
    """
    random.seed(seed)
    images = sorted(Path(images_dir).glob("*.jpg")) + sorted(Path(images_dir).glob("*.png"))
    random.shuffle(images)

    n = len(images)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    splits = {
        "train": images[:n_train],
        "val": images[n_train:n_train + n_val],
        "test": images[n_train + n_val:]
    }

    dirs = create_yolo_structure(output_dir)

    for split, files in splits.items():
        for img_path in tqdm(files, desc=f"Copying {split}"):
            label_path = Path(labels_dir) / (img_path.stem + ".txt")
            shutil.copy(img_path, dirs[f"{split}_images"])
            if label_path.exists():
                shutil.copy(label_path, dirs[f"{split}_labels"])

    print(f"\n[SPLIT SUMMARY]")
    print(f"  Train: {len(splits['train'])} images")
    print(f"  Val:   {len(splits['val'])} images")
    print(f"  Test:  {len(splits['test'])} images")


def voc_to_yolo(voc_annotations_dir: str, output_labels_dir: str, class_names: list):
    """Convert Pascal VOC XML annotations to YOLO TXT format."""
    Path(output_labels_dir).mkdir(parents=True, exist_ok=True)
    xml_files = list(Path(voc_annotations_dir).glob("*.xml"))

    for xml_path in tqdm(xml_files, desc="Converting VOC → YOLO"):
        tree = ET.parse(xml_path)
        root = tree.getroot()

        size = root.find("size")
        img_w = int(size.find("width").text)
        img_h = int(size.find("height").text)

        lines = []
        for obj in root.findall("object"):
            cls_name = obj.find("name").text
            if cls_name not in class_names:
                continue
            cls_id = class_names.index(cls_name)
            bbox = obj.find("bndbox")
            x1 = float(bbox.find("xmin").text)
            y1 = float(bbox.find("ymin").text)
            x2 = float(bbox.find("xmax").text)
            y2 = float(bbox.find("ymax").text)

            cx = (x1 + x2) / 2 / img_w
            cy = (y1 + y2) / 2 / img_h
            bw = (x2 - x1) / img_w
            bh = (y2 - y1) / img_h
            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        out_path = Path(output_labels_dir) / (xml_path.stem + ".txt")
        out_path.write_text("\n".join(lines))

    print(f"[INFO] Converted {len(xml_files)} VOC annotations to YOLO format.")


def coco_to_yolo(coco_json: str, output_dir: str):
    """Convert COCO JSON annotations to YOLO TXT format."""
    with open(coco_json) as f:
        coco = json.load(f)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    cat_map = {c["id"]: i for i, c in enumerate(coco["categories"])}
    img_map = {img["id"]: img for img in coco["images"]}
    ann_by_img = {}
    for ann in coco["annotations"]:
        ann_by_img.setdefault(ann["image_id"], []).append(ann)

    for img_id, anns in tqdm(ann_by_img.items(), desc="Converting COCO → YOLO"):
        img = img_map[img_id]
        w, h = img["width"], img["height"]
        lines = []
        for ann in anns:
            x, y, bw, bh = ann["bbox"]
            cx = (x + bw / 2) / w
            cy = (y + bh / 2) / h
            bw_n = bw / w
            bh_n = bh / h
            cls_id = cat_map[ann["category_id"]]
            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw_n:.6f} {bh_n:.6f}")

        stem = Path(img["file_name"]).stem
        (Path(output_dir) / f"{stem}.txt").write_text("\n".join(lines))

    print(f"[INFO] Converted {len(ann_by_img)} images from COCO format.")


def create_dataset_yaml(output_path: str, train: str, val: str, test: str, class_names: list):
    """Create the dataset YAML file required by Ultralytics YOLO."""
    cfg = {
        "path": str(Path(output_path).parent.resolve()),
        "train": train,
        "val": val,
        "test": test,
        "nc": len(class_names),
        "names": class_names
    }
    with open(output_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
    print(f"[INFO] Dataset YAML saved: {output_path}")


def visualize_annotations(image_path: str, label_path: str, class_names: list, save_path: str = None):
    """Visualize YOLO annotations on an image."""
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    colors = [(np.random.randint(50, 255), np.random.randint(50, 255), np.random.randint(50, 255))
              for _ in class_names]

    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            cls_id, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
            x1 = int((cx - bw / 2) * w)
            y1 = int((cy - bh / 2) * h)
            x2 = int((cx + bw / 2) * w)
            y2 = int((cy + bh / 2) * h)
            color = colors[cls_id % len(colors)]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
            cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    if save_path:
        cv2.imwrite(save_path, img)
    else:
        cv2.imshow("Annotations", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return img

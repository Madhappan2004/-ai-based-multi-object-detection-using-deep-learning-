"""
Evaluation Utilities for YOLO11l Detection System
Computes Precision, Recall, F1, mAP and visualizes results.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from collections import defaultdict
from pathlib import Path
import json
import cv2


def compute_iou(box1: list, box2: list) -> float:
    """Compute IoU between two bounding boxes [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def compute_ap(precision: list, recall: list) -> float:
    """Compute Average Precision using 11-point interpolation."""
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        prec_at_rec = [p for p, r in zip(precision, recall) if r >= t]
        ap += max(prec_at_rec) if prec_at_rec else 0.0
    return ap / 11.0


def compute_map(predictions: dict, ground_truths: dict, iou_threshold: float = 0.5) -> dict:
    """
    Compute mAP given predictions and ground truths per class.

    Args:
        predictions: {class_id: [(img_id, confidence, [x1,y1,x2,y2]), ...]}
        ground_truths: {class_id: [(img_id, [x1,y1,x2,y2]), ...]}
        iou_threshold: IoU threshold for a true positive

    Returns:
        Dictionary with per-class AP and overall mAP
    """
    all_classes = set(list(predictions.keys()) + list(ground_truths.keys()))
    class_aps = {}

    for cls_id in all_classes:
        preds = sorted(predictions.get(cls_id, []), key=lambda x: -x[1])
        gts = defaultdict(list)
        for img_id, box in ground_truths.get(cls_id, []):
            gts[img_id].append({"box": box, "matched": False})

        tp_list, fp_list = [], []
        n_gt = sum(len(v) for v in gts.values())

        for img_id, conf, pred_box in preds:
            gt_boxes = gts.get(img_id, [])
            best_iou, best_idx = 0, -1
            for i, gt in enumerate(gt_boxes):
                iou = compute_iou(pred_box, gt["box"])
                if iou > best_iou:
                    best_iou, best_idx = iou, i

            if best_iou >= iou_threshold and not gt_boxes[best_idx]["matched"]:
                tp_list.append(1)
                fp_list.append(0)
                gt_boxes[best_idx]["matched"] = True
            else:
                tp_list.append(0)
                fp_list.append(1)

        tp_cum = np.cumsum(tp_list)
        fp_cum = np.cumsum(fp_list)
        precision = tp_cum / (tp_cum + fp_cum + 1e-9)
        recall = tp_cum / (n_gt + 1e-9)

        class_aps[cls_id] = compute_ap(precision.tolist(), recall.tolist())

    mAP = np.mean(list(class_aps.values())) if class_aps else 0.0
    return {"mAP": round(mAP, 4), "class_APs": class_aps}


def compute_precision_recall_f1(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    return {
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1-Score": round(f1, 4)
    }


def plot_metrics(metrics_csv: str, save_dir: str = "results/plots"):
    """Plot training metrics from Ultralytics results.csv."""
    import pandas as pd
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(metrics_csv)
    df.columns = df.columns.str.strip()

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle("YOLO11l Training Metrics", fontsize=16, fontweight="bold")

    plots = [
        ("train/box_loss", "Box Loss", "blue"),
        ("train/cls_loss", "Class Loss", "orange"),
        ("train/dfl_loss", "DFL Loss", "green"),
        ("metrics/precision(B)", "Precision", "purple"),
        ("metrics/recall(B)", "Recall", "red"),
        ("metrics/mAP50(B)", "mAP@50", "teal"),
    ]

    for ax, (col, title, color) in zip(axes.flat, plots):
        if col in df.columns:
            ax.plot(df["epoch"], df[col], color=color, linewidth=2)
            ax.set_title(title)
            ax.set_xlabel("Epoch")
            ax.grid(True, alpha=0.3)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out = f"{save_dir}/training_metrics.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"[INFO] Saved metrics plot: {out}")
    plt.close()


def plot_confusion_matrix(matrix: np.ndarray, class_names: list, save_path: str = "results/confusion_matrix.png"):
    """Visualize confusion matrix."""
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(matrix, cmap="Blues")
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix - YOLO11l")

    thresh = matrix.max() / 2
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.0f}",
                    ha="center", va="center",
                    color="white" if matrix[i, j] > thresh else "black", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[INFO] Saved confusion matrix: {save_path}")
    plt.close()


def benchmark_inference(model_path: str, img_size: int = 640, runs: int = 100) -> dict:
    """Benchmark model inference speed."""
    from ultralytics import YOLO
    import time
    import torch

    model = YOLO(model_path)
    dummy = np.random.randint(0, 255, (img_size, img_size, 3), dtype=np.uint8)

    # Warmup
    for _ in range(10):
        model(dummy, verbose=False)

    times = []
    for _ in range(runs):
        t = time.time()
        model(dummy, verbose=False)
        times.append(time.time() - t)

    avg_ms = np.mean(times) * 1000
    std_ms = np.std(times) * 1000
    fps = 1000 / avg_ms

    result = {
        "avg_inference_ms": round(avg_ms, 2),
        "std_ms": round(std_ms, 2),
        "fps": round(fps, 1),
        "device": "GPU" if torch.cuda.is_available() else "CPU",
        "img_size": img_size,
        "runs": runs
    }
    print("\n[BENCHMARK RESULTS]")
    for k, v in result.items():
        print(f"  {k}: {v}")
    return result


def save_results_json(results: dict, path: str = "results/evaluation_results.json"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[INFO] Results saved: {path}")

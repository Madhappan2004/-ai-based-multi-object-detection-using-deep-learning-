"""
Training Script for YOLO11l Multi-Object Detection
Handles dataset preparation, training, and evaluation.
"""

import os
import yaml
import argparse
import torch
from pathlib import Path
from ultralytics import YOLO


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def train(config_path: str = "configs/train.yaml"):
    cfg = load_config(config_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Training on: {device.upper()}")
    print(f"[INFO] CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")

    # Load pretrained YOLO11l (transfer learning)
    model = YOLO(cfg.get("pretrained", "yolo11l.pt"))

    results = model.train(
        data=cfg["data"],
        epochs=cfg.get("epochs", 100),
        imgsz=cfg.get("imgsz", 640),
        batch=cfg.get("batch", 16),
        lr0=cfg.get("lr0", 0.01),
        lrf=cfg.get("lrf", 0.01),
        momentum=cfg.get("momentum", 0.937),
        weight_decay=cfg.get("weight_decay", 0.0005),
        warmup_epochs=cfg.get("warmup_epochs", 3),
        box=cfg.get("box", 7.5),
        cls=cfg.get("cls", 0.5),
        dfl=cfg.get("dfl", 1.5),
        device=device,
        project=cfg.get("project", "runs/train"),
        name=cfg.get("name", "yolo11l_custom"),
        save=True,
        save_period=cfg.get("save_period", 10),
        val=True,
        plots=True,
        workers=cfg.get("workers", 8),
        patience=cfg.get("patience", 50),
        augment=True,
        mosaic=cfg.get("mosaic", 1.0),
        mixup=cfg.get("mixup", 0.1),
        copy_paste=cfg.get("copy_paste", 0.1),
    )
    print(f"[INFO] Training complete. Best model: {results.save_dir}/weights/best.pt")
    return results


def evaluate(model_path: str, data_config: str, split: str = "val"):
    """
    Evaluate model and print mAP, Precision, Recall metrics.
    """
    model = YOLO(model_path)
    metrics = model.val(data=data_config, split=split, plots=True)

    print("\n" + "=" * 50)
    print("  EVALUATION RESULTS")
    print("=" * 50)
    print(f"  mAP@50:       {metrics.box.map50:.4f}")
    print(f"  mAP@50:95:    {metrics.box.map:.4f}")
    print(f"  Precision:    {metrics.box.mp:.4f}")
    print(f"  Recall:       {metrics.box.mr:.4f}")
    f1 = 2 * (metrics.box.mp * metrics.box.mr) / (metrics.box.mp + metrics.box.mr + 1e-9)
    print(f"  F1-Score:     {f1:.4f}")
    print("=" * 50 + "\n")
    return metrics


def export_model(model_path: str, export_format: str = "onnx"):
    """Export trained model to ONNX or TensorRT for deployment."""
    model = YOLO(model_path)
    path = model.export(format=export_format, dynamic=True, simplify=True)
    print(f"[INFO] Exported model to: {path}")


def parse_args():
    parser = argparse.ArgumentParser(description="YOLO11l Training & Evaluation")
    subparsers = parser.add_subparsers(dest="command")

    # Train
    train_p = subparsers.add_parser("train", help="Train the model")
    train_p.add_argument("--config", default="configs/train.yaml", help="Training config file")

    # Eval
    eval_p = subparsers.add_parser("eval", help="Evaluate the model")
    eval_p.add_argument("--model", required=True, help="Path to trained .pt model")
    eval_p.add_argument("--data", required=True, help="Path to dataset YAML")
    eval_p.add_argument("--split", default="val", choices=["val", "test"])

    # Export
    exp_p = subparsers.add_parser("export", help="Export model")
    exp_p.add_argument("--model", required=True, help="Path to trained .pt model")
    exp_p.add_argument("--format", default="onnx", choices=["onnx", "engine", "tflite", "coreml"])

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.command == "train":
        train(config_path=args.config)
    elif args.command == "eval":
        evaluate(args.model, args.data, args.split)
    elif args.command == "export":
        export_model(args.model, args.format)
    else:
        print("Usage: python train.py [train|eval|export] --help")

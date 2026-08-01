"""
AI-Based Multi-Object Detection System using YOLO11l
Final Year Project - Real-Time Object Detection
"""

import cv2
import torch
import numpy as np
import time
import argparse
from pathlib import Path
from ultralytics import YOLO


class MultiObjectDetector:
    """
    YOLO11l-based Multi-Object Detection System.
    Supports image, video, and real-time webcam detection.
    """

    def __init__(self, model_path: str = "models/yolo11l.pt", conf_threshold: float = 0.5, iou_threshold: float = 0.45):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = self._load_model()
        print(f"[INFO] Model loaded on: {self.device.upper()}")

    def _load_model(self) -> YOLO:
        """Load YOLO11l model from path or download pretrained."""
        model = YOLO(self.model_path)
        model.to(self.device)
        return model

    def detect_image(self, image_path: str, save_path: str = None, show: bool = False) -> dict:
        """
        Run detection on a single image.
        Returns detection results with boxes, classes, and confidences.
        """
        results = self.model(
            image_path,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device
        )
        result = results[0]
        detections = self._parse_results(result)

        if save_path:
            annotated = result.plot()
            cv2.imwrite(save_path, annotated)
            print(f"[INFO] Saved annotated image to: {save_path}")

        if show:
            annotated = result.plot()
            cv2.imshow("Detection Result", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        return detections

    def detect_video(self, video_path: str, save_path: str = None, show: bool = True) -> dict:
        """
        Run detection on a video file.
        Returns summary statistics across all frames.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        writer = None
        if save_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(save_path, fourcc, fps, (width, height))

        frame_count = 0
        all_classes = []
        inference_times = []

        print(f"[INFO] Processing video: {video_path} ({total_frames} frames)")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            start = time.time()
            results = self.model(frame, conf=self.conf_threshold, iou=self.iou_threshold, verbose=False)
            inference_times.append(time.time() - start)

            result = results[0]
            annotated = result.plot()

            if result.boxes is not None:
                classes = result.boxes.cls.cpu().numpy().astype(int)
                all_classes.extend(classes)

            # Overlay FPS
            fps_text = f"FPS: {1 / inference_times[-1]:.1f}"
            cv2.putText(annotated, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            if writer:
                writer.write(annotated)
            if show:
                cv2.imshow("YOLO11l Detection", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_count += 1

        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

        avg_fps = 1 / np.mean(inference_times) if inference_times else 0
        return {
            "frames_processed": frame_count,
            "average_fps": round(avg_fps, 2),
            "total_detections": len(all_classes),
            "avg_inference_ms": round(np.mean(inference_times) * 1000, 2)
        }

    def detect_webcam(self, camera_id: int = 0):
        """
        Real-time detection from webcam feed.
        Press 'q' to quit, 's' to save a screenshot.
        """
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera {camera_id}")

        print("[INFO] Starting webcam detection. Press 'q' to quit, 's' to screenshot.")
        frame_id = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            start = time.time()
            results = self.model(frame, conf=self.conf_threshold, iou=self.iou_threshold, verbose=False)
            fps = 1 / (time.time() - start)

            annotated = results[0].plot()
            cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("YOLO11l Real-Time Detection", annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                fname = f"results/screenshot_{frame_id}.jpg"
                cv2.imwrite(fname, annotated)
                print(f"[INFO] Screenshot saved: {fname}")
                frame_id += 1

        cap.release()
        cv2.destroyAllWindows()

    def _parse_results(self, result) -> dict:
        """Parse YOLO result object into a structured dict."""
        detections = []
        if result.boxes is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu())
                cls_id = int(box.cls[0].cpu())
                cls_name = result.names[cls_id]
                detections.append({
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": round(conf, 4),
                    "bbox": [int(x1), int(y1), int(x2), int(y2)]
                })
        return {"detections": detections, "count": len(detections)}


def parse_args():
    parser = argparse.ArgumentParser(description="YOLO11l Multi-Object Detection System")
    parser.add_argument("--source", type=str, required=True, help="Path to image/video or '0' for webcam")
    parser.add_argument("--model", type=str, default="models/yolo11l.pt", help="Path to YOLO11l model")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold (0-1)")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU threshold for NMS")
    parser.add_argument("--save", type=str, default=None, help="Output path to save results")
    parser.add_argument("--no-show", action="store_true", help="Disable display window")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    detector = MultiObjectDetector(
        model_path=args.model,
        conf_threshold=args.conf,
        iou_threshold=args.iou
    )

    source = args.source
    show = not args.no_show

    if source == "0" or source.isdigit():
        detector.detect_webcam(camera_id=int(source))
    elif source.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
        stats = detector.detect_video(source, save_path=args.save, show=show)
        print("[STATS]", stats)
    else:
        result = detector.detect_image(source, save_path=args.save, show=show)
        print(f"[RESULT] Detected {result['count']} objects:")
        for d in result["detections"]:
            print(f"  - {d['class_name']} ({d['confidence']:.2%}) at {d['bbox']}")

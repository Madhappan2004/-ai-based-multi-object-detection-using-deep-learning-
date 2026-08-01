"""
FastAPI Inference Server for YOLO11l Multi-Object Detection
Exposes REST API endpoints for image detection.
"""

import io
import base64
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(
    title="YOLO11l Multi-Object Detection API",
    description="AI-powered real-time multi-object detection using YOLO11l",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Lazy-load model
_detector = None

def get_detector():
    global _detector
    if _detector is None:
        from src.detect import MultiObjectDetector
        _detector = MultiObjectDetector(model_path="models/yolo11l.pt")
    return _detector


class DetectionResponse(BaseModel):
    success: bool
    inference_ms: float
    count: int
    detections: list
    annotated_image_b64: Optional[str] = None


@app.get("/")
def root():
    return {"message": "YOLO11l Detection API", "status": "running", "version": "1.0.0"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/detect", response_model=DetectionResponse)
async def detect(
    file: UploadFile = File(...),
    conf: float = 0.5,
    iou: float = 0.45,
    return_image: bool = True
):
    """
    Detect objects in an uploaded image.
    Returns bounding boxes, class names, confidence scores, and optionally an annotated image.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    detector = get_detector()
    detector.conf_threshold = conf
    detector.iou_threshold = iou

    start = time.time()
    results = detector.model(img, conf=conf, iou=iou, verbose=False)
    inference_ms = (time.time() - start) * 1000

    result = results[0]
    detections = []
    if result.boxes is not None:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            detections.append({
                "class_name": result.names[int(box.cls[0])],
                "class_id": int(box.cls[0]),
                "confidence": round(float(box.conf[0]), 4),
                "bbox": {"x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2)}
            })

    annotated_b64 = None
    if return_image:
        annotated = result.plot()
        _, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
        annotated_b64 = base64.b64encode(buffer).decode("utf-8")

    return DetectionResponse(
        success=True,
        inference_ms=round(inference_ms, 2),
        count=len(detections),
        detections=detections,
        annotated_image_b64=annotated_b64
    )


@app.get("/model/info")
def model_info():
    detector = get_detector()
    return {
        "model": "YOLO11l",
        "device": detector.device,
        "conf_threshold": detector.conf_threshold,
        "iou_threshold": detector.iou_threshold,
        "num_classes": len(detector.model.names),
        "classes": detector.model.names
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=False)

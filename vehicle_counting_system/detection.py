"""Detection utilities for vehicle counting using YOLOv8."""

from ultralytics import YOLO

# COCO class IDs used by YOLO models for common vehicles.
VEHICLE_CLASS_IDS = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


def load_detection_model(model_path: str = "yolov8n.pt") -> YOLO:
    """Load and return a pretrained YOLOv8 model."""
    return YOLO(model_path)


def detect_vehicles(model: YOLO, frame, conf_threshold: float = 0.35):
    """
    Run YOLOv8 + ByteTrack on a single frame and return tracked vehicles.

    Returns:
        list[dict]: each dict has track_id, class_id, class_name, confidence, bbox, centroid
    """
    # The tracker assigns persistent IDs across frames.
    results = model.track(
        source=frame,
        conf=conf_threshold,
        persist=True,
        tracker="bytetrack.yaml",
        classes=list(VEHICLE_CLASS_IDS.keys()),
        verbose=False,
    )

    tracked_vehicles = []
    result = results[0]

    # If no boxes are detected in the frame, return an empty list.
    if result.boxes is None:
        return tracked_vehicles

    for box in result.boxes:
        # Skip boxes with no tracking ID.
        if box.id is None:
            continue

        x1, y1, x2, y2 = box.xyxy[0].tolist()
        class_id = int(box.cls[0].item())
        confidence = float(box.conf[0].item())
        track_id = int(box.id[0].item())

        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        tracked_vehicles.append(
            {
                "track_id": track_id,
                "class_id": class_id,
                "class_name": VEHICLE_CLASS_IDS.get(class_id, "vehicle"),
                "confidence": confidence,
                "bbox": (int(x1), int(y1), int(x2), int(y2)),
                "centroid": (cx, cy),
            }
        )

    return tracked_vehicles

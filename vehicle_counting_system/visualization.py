"""Visualization helpers for drawing detections and count overlays."""

import cv2


def draw_counting_line(frame, line_y: int):
    """Draw a horizontal counting line across the frame."""
    h, w = frame.shape[:2]
    cv2.line(frame, (0, line_y), (w, line_y), (0, 255, 255), 2)
    cv2.putText(
        frame,
        "Counting Line",
        (10, max(30, line_y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
    )


def draw_tracked_vehicles(frame, tracked_vehicles):
    """Draw bounding boxes and tracking labels for each detected vehicle."""
    for vehicle in tracked_vehicles:
        x1, y1, x2, y2 = vehicle["bbox"]
        track_id = vehicle["track_id"]
        class_name = vehicle["class_name"]

        cv2.rectangle(frame, (x1, y1), (x2, y2), (50, 205, 50), 2)
        cv2.circle(frame, vehicle["centroid"], 4, (0, 0, 255), -1)

        label = f"ID {track_id} | {class_name}"
        cv2.putText(
            frame,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )


def draw_total_count(frame, total_count: int):
    """Show running total of counted vehicles on the frame."""
    cv2.rectangle(frame, (10, 10), (310, 60), (20, 20, 20), -1)
    cv2.putText(
        frame,
        f"Total Vehicles: {total_count}",
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2,
    )

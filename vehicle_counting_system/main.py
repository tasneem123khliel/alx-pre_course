"""Complete vehicle counting system using YOLOv8 + ByteTrack + OpenCV.

Usage:
    python main.py --input traffic.mp4 --output output_counted.mp4
"""

import argparse
import cv2

from counting import VehicleCounter
from detection import detect_vehicles, load_detection_model
from tracking import TrackHistory
from visualization import draw_counting_line, draw_total_count, draw_tracked_vehicles


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Vehicle counting with YOLOv8 and ByteTrack")
    parser.add_argument("--input", required=True, help="Path to input traffic video")
    parser.add_argument("--output", default="processed_output.mp4", help="Path to output video")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLOv8 model file")
    parser.add_argument("--line-y", type=int, default=None, help="Y-position of counting line")
    parser.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold")
    return parser.parse_args()


def setup_video_io(input_path: str, output_path: str):
    """Initialize OpenCV video capture and writer objects."""
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open input video: {input_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    return cap, writer, width, height


def process_video(args):
    """Main loop for detection, tracking, counting, visualization, and saving output."""
    model = load_detection_model(args.model)
    cap, writer, _, height = setup_video_io(args.input, args.output)

    line_y = args.line_y if args.line_y is not None else height // 2
    counter = VehicleCounter(line_y=line_y)
    history = TrackHistory(max_length=2)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1) Detect + track vehicles in the current frame.
        tracked_vehicles = detect_vehicles(model, frame, conf_threshold=args.conf)

        # 2) Update trajectory history for crossing checks.
        history.update(tracked_vehicles)

        # 3) Count each unique vehicle only once when crossing the line.
        for vehicle in tracked_vehicles:
            track_id = vehicle["track_id"]
            prev_pt, curr_pt = history.get_previous_and_current(track_id)
            counter.update_count(track_id, prev_pt, curr_pt)

        # 4) Draw overlays.
        draw_counting_line(frame, line_y)
        draw_tracked_vehicles(frame, tracked_vehicles)
        draw_total_count(frame, counter.total_count)

        # 5) Save and show processed frame.
        writer.write(frame)
        cv2.imshow("Vehicle Counting", frame)

        # Press 'q' to stop early.
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    print(f"Processing complete. Output saved to: {args.output}")
    print(f"Final vehicle count: {counter.total_count}")


def main():
    args = parse_args()
    process_video(args)


if __name__ == "__main__":
    main()

# Python Vehicle Counting System (YOLOv8 + ByteTrack)

This repository now includes a complete computer vision student project in `vehicle_counting_system/`.

## Features
- Video input loading with OpenCV.
- Vehicle detection (car, motorcycle, bus, truck) using pretrained YOLOv8.
- Multi-object tracking with ByteTrack and unique IDs.
- Horizontal counting line with one-time counting per tracked ID.
- Real-time overlays (boxes, IDs, and total count).
- Processed output video saving.
- Modular code layout:
  - `detection.py`
  - `tracking.py`
  - `counting.py`
  - `visualization.py`
  - `main.py`

## Setup
```bash
cd vehicle_counting_system
pip install -r requirements.txt
```

## Run
```bash
python main.py --input traffic.mp4 --output output_counted.mp4 --model yolov8n.pt
```

Optional arguments:
- `--line-y 360` (set custom counting line Y position)
- `--conf 0.35` (set confidence threshold)

Press `q` to quit early while processing.

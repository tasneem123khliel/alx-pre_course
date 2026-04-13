"""Tracking state management for vehicle trajectories."""

from collections import defaultdict, deque


class TrackHistory:
    """Store recent centroid positions for each tracked object ID."""

    def __init__(self, max_length: int = 2):
        self.history = defaultdict(lambda: deque(maxlen=max_length))

    def update(self, tracked_vehicles):
        """Update trajectory history with the latest centroids from current frame."""
        for vehicle in tracked_vehicles:
            self.history[vehicle["track_id"]].append(vehicle["centroid"])

    def get_previous_and_current(self, track_id: int):
        """Return the previous and current centroids for a track ID if available."""
        points = self.history.get(track_id)
        if not points or len(points) < 2:
            return None, None
        return points[-2], points[-1]

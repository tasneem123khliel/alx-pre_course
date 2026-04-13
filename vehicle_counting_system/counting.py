"""Counting logic for line-crossing based vehicle counting."""


def crossed_line(prev_point, curr_point, line_y: int) -> bool:
    """Return True if movement crosses a horizontal counting line."""
    if prev_point is None or curr_point is None:
        return False

    prev_y = prev_point[1]
    curr_y = curr_point[1]

    # Crossing occurs when y-values are on opposite sides of the line.
    return (prev_y < line_y <= curr_y) or (prev_y > line_y >= curr_y)


class VehicleCounter:
    """Count unique vehicles that cross a configured line."""

    def __init__(self, line_y: int):
        self.line_y = line_y
        self.counted_ids = set()
        self.total_count = 0

    def update_count(self, track_id: int, prev_point, curr_point):
        """Update count for a track if it crosses the line and was not counted before."""
        if track_id in self.counted_ids:
            return

        if crossed_line(prev_point, curr_point, self.line_y):
            self.counted_ids.add(track_id)
            self.total_count += 1

import supervision as sv

class VehicleTracker:

    def __init__(self):

        self.tracker = sv.ByteTrack()

    def track(self, detections):

        tracked_detections = self.tracker.update_with_detections(
            detections
        )

        return tracked_detections
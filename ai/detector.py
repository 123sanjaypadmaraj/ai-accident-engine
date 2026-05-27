from ultralytics import YOLO

class VehicleDetector:

    def __init__(self):

        self.model = YOLO("yolov8n.pt")

        # Vehicle classes only
        self.vehicle_classes = [2, 3, 5, 7]

    def detect(self, frame):

        results = self.model(
            frame,
            classes=self.vehicle_classes,
            verbose=False
        )

        return results
import cv2
import supervision as sv

from ai.detector import VehicleDetector
from ai.tracker import VehicleTracker
from utils.fps import FPSCounter

# =========================
# INITIALIZE COMPONENTS
# =========================

detector = VehicleDetector()

tracker = VehicleTracker()

fps_counter = FPSCounter()

# =========================
# STREAM SOURCE
# =========================

STREAM_URL = "http://127.0.0.1:5000/video_feed"

cap = cv2.VideoCapture(STREAM_URL)

# =========================
# ANNOTATORS
# =========================

box_annotator = sv.BoxAnnotator()

label_annotator = sv.LabelAnnotator()

trace_annotator = sv.TraceAnnotator()

# =========================
# MAIN LOOP
# =========================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame")
        break

    # =====================
    # DETECTION
    # =====================

    results = detector.detect(frame)

    detections = sv.Detections.from_ultralytics(
        results[0]
    )

    # =====================
    # TRACKING
    # =====================

    tracked_detections = tracker.track(
        detections
    )

    # =====================
    # LABELS
    # =====================

    labels = []

    if tracked_detections.tracker_id is not None:

        for tracker_id in tracked_detections.tracker_id:

            labels.append(
                f"Vehicle ID {tracker_id}"
            )

    # =====================
    # DRAW TRAJECTORIES
    # =====================

    annotated_frame = trace_annotator.annotate(
        scene=frame,
        detections=tracked_detections
    )

    # =====================
    # DRAW BOXES
    # =====================

    annotated_frame = box_annotator.annotate(
        scene=annotated_frame,
        detections=tracked_detections
    )

    # =====================
    # DRAW LABELS
    # =====================

    annotated_frame = label_annotator.annotate(
        scene=annotated_frame,
        detections=tracked_detections,
        labels=labels
    )

    # =====================
    # FPS COUNTER
    # =====================

    fps = fps_counter.update()

    cv2.putText(
        annotated_frame,
        f"FPS: {fps}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # =====================
    # TITLE
    # =====================

    cv2.putText(
        annotated_frame,
        "AI Traffic Monitoring System",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 255),
        2
    )

    # =====================
    # SHOW WINDOW
    # =====================

    cv2.imshow(
        "Traffic AI System",
        annotated_frame
    )

    # ESC KEY TO EXIT

    if cv2.waitKey(1) == 27:
        break

# =========================
# CLEANUP
# =========================

cap.release()

cv2.destroyAllWindows()
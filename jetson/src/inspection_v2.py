
import cv2
import numpy as np
import time

from pathlib import Path
from ultralytics import YOLO


# Configuration
PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_DIR / "models" / "gear_v1.pt"

CAMERA_ID = 0
CONFIDENCE_THRESHOLD = 0.5
IMAGE_SIZE = 640
BACKGROUND_THRESHOLD = 30

# HSV blue color range
LOWER_BLUE = np.array([90, 50, 40], dtype=np.uint8)
UPPER_BLUE = np.array([140, 255, 255], dtype=np.uint8)

BLUE_RATIO_THRESHOLD = 0.35


def inspect_color(roi):
    """Check the amount of blue pixels in the ROI."""

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    blue_mask = cv2.inRange(
        hsv,
        LOWER_BLUE,
        UPPER_BLUE
    )

    blue_pixels = cv2.countNonZero(blue_mask)
    total_pixels = blue_mask.size

    blue_ratio = blue_pixels / total_pixels
    color_ok = blue_ratio >= BLUE_RATIO_THRESHOLD

    return color_ok, blue_ratio


def create_foreground_mask(frame, background):
    difference = cv2.absdiff(frame, background)

    max_difference = np.max(difference, axis=2)

    _, mask = cv2.threshold(
        max_difference,
        BACKGROUND_THRESHOLD,
        255,
        cv2.THRESH_BINARY
    )

    kernel = np.ones((3, 3), dtype=np.uint8)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask


def find_gear_contour(mask, x1, y1, x2, y2):
    padding = 8

    height, width = mask.shape

    left = max(0, x1 - padding)
    top = max(0, y1 - padding)
    right = min(width, x2 + padding)
    bottom = min(height, y2 + padding)

    roi_mask = mask[top:bottom, left:right]

    if roi_mask.size == 0:
        return None

    contours, _ = cv2.findContours(
        roi_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)

    if cv2.contourArea(contour) < 100:
        return None

    contour[:, :, 0] += left
    contour[:, :, 1] += top

    return contour




def main():

    model = YOLO(str(MODEL_PATH))

    cap = cv2.VideoCapture(CAMERA_ID)

    background = None

    if not cap.isOpened():
        print("ERROR: Cannot open camera.")
        return

    fps = 0.0

    try:
        while True:

            start_time = time.perf_counter()

            ret, frame = cap.read()

            if not ret:
                print("ERROR: Cannot read camera frame.")
                break

            raw_frame = frame.copy()
            foreground_mask = None


            if background is not None:
                foreground_mask = create_foreground_mask(
                    raw_frame,
                    background
                )

                cv2.imshow("Foreground mask", foreground_mask)



            # AI object detection
            result = model.predict(
                source=frame,
                device=0,
                imgsz=IMAGE_SIZE,
                conf=CONFIDENCE_THRESHOLD,
                verbose=False
            )[0]

            display = frame.copy()

            height, width = frame.shape[:2]

            ok_count = 0
            nok_count = 0

            # Inspect each detected object
            for box in result.boxes:

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                confidence = float(box.conf[0])

                # Keep coordinates inside the image
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(width, x2)
                y2 = min(height, y2)

                if x2 <= x1 or y2 <= y1:
                    continue

                # Crop from the original frame
                roi = frame[y1:y2, x1:x2]

                # Color inspection
                color_ok, blue_ratio = inspect_color(roi)

                if color_ok:
                    color = (0, 255, 0)
                    status = "COLOR OK"
                    ok_count += 1
                else:
                    color = (0, 0, 255)
                    status = "COLOR NOK"
                    nok_count += 1

                # Bounding box
                cv2.rectangle(
                    display,
                    (x1, y1),
                    (x2 - 1, y2 - 1),
                    color,
                    2
                )

                if foreground_mask is not None:
                    contour = find_gear_contour(
                        foreground_mask,
                        x1, y1, x2, y2
                    )

                    if contour is not None:
                        cv2.drawContours(
                            display,
                            [contour],
                            -1,
                            (0, 255, 255),
                            2
                        )

                label = (
                    f"{status} "
                    f"{blue_ratio * 100:.0f}%"
                )

                cv2.putText(
                    display,
                    label,
                    (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

                cv2.putText(
                    display,
                    f"AI: {confidence:.2f}",
                    (x1 + 4, y1 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1
                )





            # Processing speed
            elapsed = time.perf_counter() - start_time

            current_fps = 1.0 / max(elapsed, 0.000001)

            fps = current_fps if fps == 0 else (
                0.9 * fps + 0.1 * current_fps
            )

            # Information panel
            cv2.rectangle(
                display,
                (0, 0),
                (width, 30),
                (30, 30, 30),
                -1
            )

            summary = (
                f"FPS: {fps:.1f} | "
                f"Detected: {ok_count + nok_count} | "
                f"Color OK: {ok_count} | "
                f"Color NOK: {nok_count}"
            )

            cv2.putText(
                display,
                summary,
                (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            cv2.imshow(
                "Industrial Quality Inspection",
                display
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("b"):
                background = raw_frame.copy()
                print("Background captured.")


            if key == ord("q") or key == 27:
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

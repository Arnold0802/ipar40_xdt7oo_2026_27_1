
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

EXPECTED_HOLE_COUNT = 1
EXPECTED_HOLE_CORNERS = 4

MIN_HOLE_ASPECT_RATIO = 0.80
MIN_HOLE_RECTANGULARITY = 0.85

MIN_HOLE_SIZE_RATIO = 0.15
MAX_HOLE_SIZE_RATIO = 0.21

MAX_HOLE_OFFSET_RATIO = 0.03

EXPECTED_TEETH = 12
RADIAL_SAMPLES = 720
TOOTH_RADIUS_THRESHOLD = 0.87

MIN_TOOTH_HEIGHT_RATIO = 0.94
MIN_TOOTH_WIDTH_RATIO = 0.77

PIXELS_PER_MM = 3.2
EXPECTED_DIAMETER_MM = 60.0
DIAMETER_TOLERANCE_MM = 5.0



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


def find_gear_contours(mask, x1, y1, x2, y2):
    padding = 8

    height, width = mask.shape

    left = max(0, x1 - padding)
    top = max(0, y1 - padding)
    right = min(width, x2 + padding)
    bottom = min(height, y2 + padding)

    roi_mask = mask[top:bottom, left:right]

    if roi_mask.size == 0:
        return None, []

    contours, hierarchy = cv2.findContours(
        roi_mask,
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if hierarchy is None:
        return None, []

    hierarchy = hierarchy[0]

    outer_indices = [
        i for i in range(len(contours))
        if hierarchy[i][3] == -1
    ]

    if not outer_indices:
        return None, []

    outer_index = max(
        outer_indices,
        key=lambda i: cv2.contourArea(contours[i])
    )

    outer_contour = contours[outer_index]

    if cv2.contourArea(outer_contour) < 100:
        return None, []

    holes = [
        contours[i]
        for i in range(len(contours))
        if hierarchy[i][3] == outer_index
        and cv2.contourArea(contours[i]) >= 25
    ]

    for contour in [outer_contour] + holes:
        contour[:, :, 0] += left
        contour[:, :, 1] += top

    return outer_contour, holes


def measure_hole(outer_contour, hole):

    gear_center, gear_radius = cv2.minEnclosingCircle(
        outer_contour
    )

    gear_diameter = 2 * gear_radius

    hole_center, (w, h), angle = cv2.minAreaRect(hole)

    if min(w, h) <= 0 or gear_diameter <= 0:
        return None

    aspect_ratio = min(w, h) / max(w, h)

    rectangularity = cv2.contourArea(hole) / (w * h)

    perimeter = cv2.arcLength(hole, True)

    polygon = cv2.approxPolyDP(
        hole,
        0.03 * perimeter,
        True
    )

    size_ratio = ((w + h) / 2) / gear_diameter

    offset = np.linalg.norm(
        np.array(hole_center) - np.array(gear_center)
    )

    offset_ratio = offset / gear_diameter

    return {
        "gear_center": gear_center,
        "hole_center": hole_center,
        "corners": len(polygon),
        "aspect_ratio": aspect_ratio,
        "rectangularity": rectangularity,
        "size_ratio": size_ratio,
        "offset_ratio": offset_ratio
    }

def inspect_hole(holes, metrics):

    defects = []

    if len(holes) != EXPECTED_HOLE_COUNT:
        return False, ["COUNT"]

    if metrics is None:
        return False, ["MEASUREMENT"]

    if (
        metrics["corners"] != EXPECTED_HOLE_CORNERS
        or metrics["aspect_ratio"] < MIN_HOLE_ASPECT_RATIO
        or metrics["rectangularity"] < MIN_HOLE_RECTANGULARITY
    ):
        defects.append("SHAPE")

    if not (
        MIN_HOLE_SIZE_RATIO
        <= metrics["size_ratio"]
        <= MAX_HOLE_SIZE_RATIO
    ):
        defects.append("SIZE")

    if metrics["offset_ratio"] > MAX_HOLE_OFFSET_RATIO:
        defects.append("OFFSET")

    return len(defects) == 0, defects

def create_radial_profile(contour):

    center, radius = cv2.minEnclosingCircle(contour)

    cx, cy = center

    x, y, w, h = cv2.boundingRect(contour)

    mask = np.zeros((h, w), dtype=np.uint8)

    local_contour = contour.copy()
    local_contour[:, :, 0] -= x
    local_contour[:, :, 1] -= y

    cv2.drawContours(
        mask,
        [local_contour],
        -1,
        255,
        cv2.FILLED
    )

    angles = np.linspace(
        0,
        2 * np.pi,
        RADIAL_SAMPLES,
        endpoint=False
    )

    radii = np.arange(
        0,
        int(np.ceil(radius)) + 2,
        dtype=np.float32
    )

    map_x = (
        cx - x + np.cos(angles[:, None]) * radii
    ).astype(np.float32)

    map_y = (
        cy - y + np.sin(angles[:, None]) * radii
    ).astype(np.float32)

    polar_mask = cv2.remap(
        mask,
        map_x,
        map_y,
        cv2.INTER_NEAREST
    )

    profile = np.max(
        np.where(polar_mask > 0, radii, 0),
        axis=1
    )

    return center, radius, profile

def detect_teeth(contour):

    center, radius, profile = create_radial_profile(
        contour
    )

    profile = sum(
        np.roll(profile, shift)
        for shift in range(-3, 4)
    ) / 7.0


    if radius <= 0:
        return []

    threshold = radius * TOOTH_RADIUS_THRESHOLD

    above = profile >= threshold

    starts = np.flatnonzero(
        above & ~np.roll(above, 1)
    )

    teeth = []

    for start in starts:

        length = 0

        while (
            length < RADIAL_SAMPLES
            and above[(start + length) % RADIAL_SAMPLES]
        ):
            length += 1

        if length < 4:
            continue

        indices = (
            start + np.arange(length)
        ) % RADIAL_SAMPLES

        peak_index = indices[
            np.argmax(profile[indices])
        ]

        angle = (
            peak_index * 2 * np.pi / RADIAL_SAMPLES
        )

        peak_radius = profile[peak_index]

        px = int(center[0] + np.cos(angle) * peak_radius)
        py = int(center[1] + np.sin(angle) * peak_radius)

        teeth.append({
            "position": (px, py),
            "height_ratio": peak_radius / radius,
            "width_deg": length * 360 / RADIAL_SAMPLES
        })

    return teeth

def measure_tooth_uniformity(teeth):

    if not teeth:
        return None

    heights = [
        tooth["height_ratio"]
        for tooth in teeth
    ]

    widths = [
        tooth["width_deg"]
        for tooth in teeth
    ]

    height_ratio = min(heights) / np.median(heights)

    width_ratio = min(widths) / np.median(widths)

    return height_ratio, width_ratio


def inspect_teeth(teeth, uniformity):

    if len(teeth) != EXPECTED_TEETH:
        return False, ["COUNT"]

    if uniformity is None:
        return False, ["MEASUREMENT"]

    height_ratio, width_ratio = uniformity

    defects = []

    if height_ratio < MIN_TOOTH_HEIGHT_RATIO:
        defects.append("HEIGHT")

    if width_ratio < MIN_TOOTH_WIDTH_RATIO:
        defects.append("WIDTH")

    return len(defects) == 0, defects



def main():

    ok_count = 0
    nok_count = 0
    na_count = 0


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

                # Color inspection
                color_ok, blue_ratio = inspect_color(roi)

                if color_ok:
                    color = (0, 255, 0)
                    status = "COLOR OK"
                else:
                    color = (0, 0, 255)
                    status = "COLOR NOK"

                hole_ok = None
                teeth_ok = None

                contour = None
                holes = []
                metrics = None

                if foreground_mask is not None:
                    contour, holes = find_gear_contours(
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

                        cv2.drawContours(
                            display,
                            holes,
                            -1,
                            (255, 255, 0),
                            2
                        )

                        #cv2.putText(
                        #    display,
                        #    f"Holes: {len(holes)}",
                        #    (x1, min(height - 5, y2 + 16)),
                        #    cv2.FONT_HERSHEY_SIMPLEX,
                        #    0.5,
                        #    (255, 255, 0),
                        #    1
                        #)

                        if len(holes) == 1:

                            metrics = measure_hole(contour, holes[0])

                            if metrics is not None:
                            
                                gx, gy = map(int, metrics["gear_center"])
                                hx, hy = map(int, metrics["hole_center"])

                                cv2.circle(display, (gx, gy), 4, (255, 0, 255), -1)
                                cv2.circle(display, (hx, hy), 3, (255, 255, 0), -1)

                                cv2.line(
                                    display,
                                    (gx, gy),
                                    (hx, hy),
                                    (255, 0, 255),
                                    1
                                )

                                info = (
                                    f"C:{metrics['corners']} "
                                    f"AR:{metrics['aspect_ratio']:.2f} "
                                    f"R:{metrics['rectangularity']:.2f}"
                                )

                                cv2.putText(
                                    display,
                                    info,
                                    (x1, min(height - 25, y2 + 32)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.45,
                                    (255, 255, 0),
                                    1
                                )

                                info = (
                                    f"Size:{metrics['size_ratio'] * 100:.1f}% "
                                    f"Off:{metrics['offset_ratio'] * 100:.1f}%"
                                )

                                cv2.putText(
                                    display,
                                    info,
                                    (x1, min(height - 5, y2 + 48)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.45,
                                    (255, 255, 0),
                                    1
                                )

                if contour is not None:

                    hole_ok, hole_defects = inspect_hole(
                        holes,
                        metrics
                    )
                
                    if hole_ok:
                        hole_color = (0, 255, 0)
                        hole_status = "HOLE OK"
                    else:
                        hole_color = (0, 0, 255)
                        hole_status = "HOLE NOK: " + ", ".join(hole_defects)
                
                else:
                    hole_color = (0, 255, 255)
                    hole_status = "HOLE N/A"
                
                cv2.putText(
                    display,
                    hole_status,
                    (x1, min(height - 5, y2 + 16)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    hole_color,
                    2
                )

                if contour is not None:

                    teeth = detect_teeth(contour)

                    uniformity = measure_tooth_uniformity(teeth)

                    teeth_ok, teeth_defects = inspect_teeth(
                        teeth,
                        uniformity
                    )

                    if teeth_ok:
                        teeth_color = (0, 255, 0)
                        teeth_status = "TEETH OK"
                    else:
                        teeth_color = (0, 0, 255)
                        teeth_status = "TEETH NOK: " + ", ".join(teeth_defects)




                    for tooth in teeth:
                    
                        cv2.circle(
                            display,
                            tooth["position"],
                            4,
                            (0, 165, 255),
                            -1
                        )

                    cv2.putText(
                        display,
                        f"{teeth_status} {len(teeth)}/{EXPECTED_TEETH}",
                        (x1 + 4, y1 + 36),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        teeth_color,
                        2
                    )

                    uniformity = measure_tooth_uniformity(teeth)

                    if uniformity is not None:
                    
                        tooth_height_ratio, tooth_width_ratio = uniformity
                    
                        tooth_info = (
                            f"H:{tooth_height_ratio:.2f} "
                            f"W:{tooth_width_ratio:.2f}"
                        )
                    
                        cv2.putText(
                            display,
                            tooth_info,
                            (x1 + 4, y1 + 52),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 165, 255),
                            2
                        )

                #if contour is not None:
                #    _, gear_radius = cv2.minEnclosingCircle(contour)
#
                #    diameter_px = 2 * gear_radius
#
                #    cv2.putText(
                #        display,
                #        f"D: {diameter_px:.1f} px",
                #        (x1 + 4, y1 + 68),
                #        cv2.FONT_HERSHEY_SIMPLEX,
                #        0.5,
                #        (255, 255, 0),
                #        2
                #    )


                size_ok = None
                size_status = "SIZE N/A"
                size_color = (0, 255, 255)

                if contour is not None:

                    _, gear_radius = cv2.minEnclosingCircle(contour)

                    diameter_px = 2 * gear_radius
                    diameter_mm = diameter_px / PIXELS_PER_MM

                    size_ok = (
                        abs(diameter_mm - EXPECTED_DIAMETER_MM)
                        <= DIAMETER_TOLERANCE_MM
                    )

                    if size_ok:
                        size_color = (0, 255, 0)
                        size_status = "SIZE OK"
                    else:
                        size_color = (0, 0, 255)
                        size_status = "SIZE NOK"

                    size_status += f" {diameter_mm:.1f} mm"

                cv2.putText(
                    display,
                    size_status,
                    (x1 + 4, y1 + 68),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    size_color,
                    2
                )

# Final quality inspection
                checks = {
                    "COLOR": color_ok,
                    "HOLE": hole_ok,
                    "TEETH": teeth_ok,
                    "SIZE": size_ok
                }

                defects = [
                    name
                    for name, passed in checks.items()
                    if passed is not None and not passed
                ]

                if defects:
                    final_status = "NOK: " + ", ".join(defects)
                    final_color = (0, 0, 255)
                    nok_count += 1

                elif any(value is None for value in checks.values()):
                    final_status = "N/A"
                    final_color = (0, 255, 255)
                    na_count += 1

                else:
                    final_status = "OK"
                    final_color = (0, 255, 0)
                    ok_count += 1

                cv2.rectangle(
                    display,
                    (x1, y1),
                    (x2 - 1, y2 - 1),
                    final_color,
                    2
                )




                cv2.putText(
                    display,
                    final_status,
                    (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    final_color,
                    2
                )

                cv2.putText(
                    display,
                    f"{status} {blue_ratio * 100:.0f}% AI:{confidence:.2f}",
                    (x1 + 4, y1 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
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
                f"Detected: {ok_count + nok_count + na_count} | "
                f"OK: {ok_count} | "
                f"NOK: {nok_count} | "
                f"N/A: {na_count}"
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

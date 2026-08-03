import cv2
import numpy as np


def analyze_image(image):

    # Convert PIL image to OpenCV
    image_cv = np.array(image)
    image_cv = cv2.cvtColor(image_cv, cv2.COLOR_RGB2BGR)

    # ---------------- ROI ----------------
    height, width = image_cv.shape[:2]

    left = int(width * 0.05)
    right = int(width * 0.95)

    top = int(height * 0.05)
    bottom = int(height * 0.95)

    roi = image_cv[top:bottom, left:right]

    # -------------- Preprocessing --------------
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    normalized = cv2.normalize(
        roi_gray,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    blurred = cv2.GaussianBlur(
        normalized,
        (5,5),
        0
    )

    # -------------- Blob Detector --------------

    params = cv2.SimpleBlobDetector_Params()

    params.filterByArea = True
    params.minArea = 15
    params.maxArea = 5000

    params.filterByCircularity = True
    params.minCircularity = 0.45

    params.filterByConvexity = True
    params.minConvexity = 0.5

    params.filterByInertia = True
    params.minInertiaRatio = 0.3

    params.filterByColor = False

    detector = cv2.SimpleBlobDetector_create(params)

    keypoints = detector.detect(blurred)

    # Draw circles

    result = cv2.cvtColor(
        blurred,
        cv2.COLOR_GRAY2RGB
    )

    bubble_sizes = []

    for point in keypoints:

        x = int(point.pt[0])
        y = int(point.pt[1])

        radius = int(point.size / 2)

        cv2.circle(
            result,
            (x, y),
            radius,
            (255, 0, 0),
            2
        )

        bubble_sizes.append(point.size)

    # Statistics

    if len(bubble_sizes) > 0:

        average_size = float(np.mean(bubble_sizes))
        largest = float(np.max(bubble_sizes))
        smallest = float(np.min(bubble_sizes))

        total_area = 0

        for size in bubble_sizes:

            radius = size / 2

            total_area += np.pi * radius * radius

    else:

        average_size = 0
        largest = 0
        smallest = 0
        total_area = 0

    return {

        "processed_image": result,

        "bubble_count": len(keypoints),

        "average_size": average_size,

        "largest_bubble": largest,

        "smallest_bubble": smallest,

        "total_area": total_area

    }
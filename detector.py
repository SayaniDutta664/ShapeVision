import cv2
import numpy as np

# -----------------------------------------------------
# Shape Detection Function
# -----------------------------------------------------
def detect_shape(contour):
    shape = "Unidentified"
    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
    sides = len(approx)

    if sides == 3:
        shape = "Triangle"
    elif sides == 4:
        (x, y, w, h) = cv2.boundingRect(approx)
        aspect_ratio = w / float(h)
        shape = "Square" if 0.9 <= aspect_ratio <= 1.1 else "Rectangle"
    elif sides == 5:
        shape = "Pentagon"
    elif sides == 6:
        shape = "Hexagon"
    else:
        shape = "Circle"
    return shape


# -----------------------------------------------------
# Robust Color Detection using K-Means (Fixed Version)
# -----------------------------------------------------
def detect_color(frame, contour):
    mask = np.zeros(frame.shape[:2], np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    masked = cv2.bitwise_and(frame, frame, mask=mask)

    # Extract only the contour pixels
    pixels = masked[np.where(mask == 255)]
    if len(pixels) == 0:
        return "Unknown"

    # Convert to HSV and cluster to get dominant color
    pixels_hsv = cv2.cvtColor(np.uint8([pixels]), cv2.COLOR_BGR2HSV)[0]
    pixels_hsv = np.float32(pixels_hsv)

    # Apply K-means
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    K = 2
    _, labels, centers = cv2.kmeans(pixels_hsv, K, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    dominant_color = centers[np.argmax(np.bincount(labels.flatten()))]
    h, s, v = dominant_color

    # Handle extreme cases
    if v < 50:
        return "Black"
    if v > 210 and s < 40:
        return "White"
    if s < 60 and 50 < v < 210:
        return "Gray"

    # Hue-based classification (more reliable than masks)
    if (h < 10) or (h >= 170):
        return "Red"
    elif 10 <= h < 25:
        return "Orange"
    elif 25 <= h < 35:
        return "Yellow"
    elif 35 <= h < 85:
        return "Green"
    elif 85 <= h < 125:
        return "Blue"
    elif 125 <= h < 160:
        return "Purple"
    else:
        return "Unknown"


# -----------------------------------------------------
# Global Counters
# -----------------------------------------------------
shape_counter = {
    "Circle": 0,
    "Triangle": 0,
    "Square": 0,
    "Rectangle": 0,
    "Pentagon": 0,
    "Hexagon": 0,
    "Unknown": 0
}

color_counter = {
    "Red": 0,
    "Orange": 0,
    "Yellow": 0,
    "Green": 0,
    "Blue": 0,
    "Purple": 0,
    "White": 0,
    "Black": 0,
    "Gray": 0,
    "Unknown": 0
}


# -----------------------------------------------------
# Frame Generator (Main Loop)
# -----------------------------------------------------
def generate_frames():
    cap = cv2.VideoCapture(0)

    while True:
        success, frame = cap.read()
        if not success:
            break

        blurred = cv2.GaussianBlur(frame, (7, 7), 0)
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 40, 150)
        edges = cv2.dilate(edges, None, iterations=1)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 1500:
                shape = detect_shape(contour)
                color = detect_color(frame, contour)

                shape_counter[shape] = shape_counter.get(shape, 0) + 1
                color_counter[color] = color_counter.get(color, 0) + 1

                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cX = int(M["m10"] / M["m00"])
                    cY = int(M["m01"] / M["m00"])
                else:
                    cX, cY = 0, 0

                cv2.drawContours(frame, [contour], -1, (0, 255, 255), 2)
                label = f"{color} {shape}"
                cv2.putText(frame, label, (cX - 60, cY - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Summary box
        cv2.rectangle(frame, (0, 0), (300, 200), (0, 0, 0), -1)
        cv2.putText(frame, "Detected Shapes:", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y = 40
        for shape, count in shape_counter.items():
            if count > 0:
                cv2.putText(frame, f"{shape}: {count}", (10, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                y += 20

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()
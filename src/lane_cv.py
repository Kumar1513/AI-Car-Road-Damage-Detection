import cv2
import numpy as np

def region_of_interest(img, vertices):
    mask = np.zeros_like(img)
    cv2.fillPoly(mask, [np.array(vertices, dtype=np.int32)], 255)
    return cv2.bitwise_and(img, mask)

def draw_lines(img, lines, color=(0,255,0), thickness=6):
    if lines is None:
        return img
    for x1, y1, x2, y2 in lines:
        cv2.line(img, (x1, y1), (x2, y2), color, thickness)
    return img

def detect_lanes(frame):
    h, w = frame.shape[:2]

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    roi = region_of_interest(edges, [(0,h), (int(0.45*w), int(0.6*h)), (int(0.55*w), int(0.6*h)), (w,h)])
    lines = cv2.HoughLinesP(roi, 1, np.pi/180, threshold=60, minLineLength=60, maxLineGap=120)

    overlay = frame.copy()
    if lines is not None:
        overlay = draw_lines(overlay, lines[:,0,:])

    return overlay

import cv2
import numpy as np


def segment_planter_opencv(img) -> np.ndarray:
    """Return binary mask (uint8) of planter using colour/edge heuristics."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # broad mask: non-background (assume light/white bg in reference photo)
    lower = np.array([0, 0, 0])
    upper = np.array([180, 255, 245])
    mask = cv2.inRange(hsv, lower, upper)
    # remove very bright background
    _, bg = cv2.threshold(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 240, 255, cv2.THRESH_BINARY)
    mask = cv2.bitwise_and(mask, cv2.bitwise_not(bg))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask

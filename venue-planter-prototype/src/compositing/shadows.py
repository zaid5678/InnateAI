import cv2
import numpy as np


def contact_shadow(mask, blur=15, opacity=0.45) -> np.ndarray:
    shadow = mask.copy().astype(np.float32) / 255.0
    shadow = cv2.GaussianBlur(shadow, (blur * 2 + 1, blur * 2 + 1), 0)
    shadow = (shadow * 255 * opacity).astype(np.uint8)
    return shadow


def directional_shadow(mask, angle_deg=45, length=40, blur=9, opacity=0.35) -> np.ndarray:
    h, w = mask.shape[:2]
    shadow = np.zeros((h, w), dtype=np.float32)
    ys, xs = np.where(mask > 0)
    rad = np.deg2rad(angle_deg)
    for y, x in zip(ys[::4], xs[::4]):
        for i in range(1, length + 1):
            ny = int(y + i * np.sin(rad))
            nx = int(x + i * np.cos(rad))
            if 0 <= ny < h and 0 <= nx < w:
                shadow[ny, nx] += (1 - i / (length + 1))
    shadow = cv2.GaussianBlur(shadow, (blur * 2 + 1, blur * 2 + 1), 0)
    shadow = (np.clip(shadow, 0, 1) * 255 * opacity).astype(np.uint8)
    return shadow

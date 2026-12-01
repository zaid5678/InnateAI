import numpy as np


def is_upright(img) -> bool:
    h, w = img.shape[:2]
    return h >= w * 0.9


def center_crop(img, frac=0.8):
    h, w = img.shape[:2]
    ch, cw = int(h * frac), int(w * frac)
    y0 = (h - ch) // 2
    x0 = (w - cw) // 2
    return img[y0:y0 + ch, x0:x0 + cw]

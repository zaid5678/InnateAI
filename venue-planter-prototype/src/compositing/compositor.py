import cv2
import numpy as np
import os


def composite(scene, planter_img, mask, position=(0.5, 0.85), scale_px=200):
    scene = scene.copy()
    h, w = scene.shape[:2]
    ph, pw = planter_img.shape[:2]
    # resize planter
    new_w = scale_px
    new_h = int(ph * (new_w / pw))
    resized = cv2.resize(planter_img, (new_w, new_h))
    resized_mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    warped, warped_mask = __import__("src.compositing.perspective", fromlist=["warp_to_ground"]).warp_to_ground(
        resized, resized_mask, scale_px)
    # position
    x = int(w * position[0] - new_w // 2)
    y = int(h * position[1] - new_h)
    x = max(0, min(x, w - new_w))
    y = max(0, min(y, h - new_h))
    # shadows
    from src.compositing import shadows
    cshadow = shadows.contact_shadow(warped_mask)
    dshadow = shadows.directional_shadow(warped_mask)
    # apply shadows onto scene (darken)
    roi = scene[y:y + new_h, x:x + new_w]
    shadow_layer = cv2.max(cshadow, dshadow)
    # darken where shadow
    dark = roi.astype(np.float32)
    factor = 1.0 - (shadow_layer.astype(np.float32) / 255.0) * 0.5
    dark = dark * factor[:, :, None] if dark.ndim == 3 else dark * factor
    scene[y:y + new_h, x:x + new_w] = dark.astype(np.uint8)
    # alpha blend planter
    alpha = (warped_mask.astype(np.float32) / 255.0)[:, :, None]
    roi = scene[y:y + new_h, x:x + new_w].astype(np.float32)
    blended = roi * (1 - alpha) + warped.astype(np.float32) * alpha
    scene[y:y + new_h, x:x + new_w] = blended.astype(np.uint8)
    return scene

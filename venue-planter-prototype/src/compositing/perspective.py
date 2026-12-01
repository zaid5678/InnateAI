import cv2
import numpy as np


def warp_to_ground(planter_img, mask, scale, angle_deg=0.0):
    h, w = planter_img.shape[:2]
    # simple perspective: squash vertically to simulate ground plane
    pts_src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    shrink = 0.6
    pts_dst = np.float32([[w * 0.1, h * (1 - shrink)],
                          [w * 0.9, h * (1 - shrink)],
                          [w, h], [0, h]])
    M = cv2.getPerspectiveTransform(pts_src, pts_dst)
    warped = cv2.warpPerspective(planter_img, M, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_TRANSPARENT)
    warped_mask = cv2.warpPerspective(mask, M, (w, h), flags=cv2.INTER_NEAREST,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return warped, warped_mask

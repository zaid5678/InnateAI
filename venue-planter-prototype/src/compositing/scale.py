from src.config import DOOR_HEIGHT_M


def estimate_scale_px_per_m(image_height_px: int, door_height_px: int | None = None) -> float:
    if door_height_px and door_height_px > 0:
        return door_height_px / DOOR_HEIGHT_M
    # fallback: assume entrance occupies ~40% of image height
    return (image_height_px * 0.4) / DOOR_HEIGHT_M

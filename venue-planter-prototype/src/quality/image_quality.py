from src.imagery.validation import image_quality_ok


def gate(img) -> tuple[bool, list[str]]:
    return image_quality_ok(img)

"""YOLO label format: one line per object, `class cx cy w h`, all normalized to 0..1."""


def yolo_line(cls: int, x0: float, y0: float, x1: float, y1: float, img_w: int, img_h: int) -> str | None:
    """Pixel corner box -> YOLO line. Clips to the image; returns None if under 2 px after clipping."""
    x0, x1 = max(0.0, x0), min(float(img_w), x1)
    y0, y1 = max(0.0, y0), min(float(img_h), y1)
    w, h = x1 - x0, y1 - y0
    if w < 2 or h < 2:
        return None
    return f"{cls} {(x0 + w / 2) / img_w:.6f} {(y0 + h / 2) / img_h:.6f} {w / img_w:.6f} {h / img_h:.6f}"

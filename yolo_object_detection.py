"""IoU and non-maximum suppression for detection boxes."""
from __future__ import annotations

def iou(a, b) -> float:
    ax, ay, aw, ah = a[:4]
    bx, by, bw, bh = b[:4]
    if min(aw, ah, bw, bh) <= 0:
        raise ValueError("box size must be positive")
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union

def nms(boxes: list[tuple], cutoff: float) -> list[tuple]:
    if not boxes or not 0 <= cutoff <= 1:
        raise ValueError("boxes and cutoff required")
    ordered = sorted(boxes, key=lambda box: box[4], reverse=True)
    kept = []
    while ordered:
        current = ordered.pop(0)
        kept.append(current)
        ordered = [box for box in ordered if iou(current, box) < cutoff]
    return kept

def main() -> None:
    print(nms([(0, 0, 2, 2, 0.9), (0, 0, 2, 2, 0.4)], 0.5))

if __name__ == "__main__":
    main()

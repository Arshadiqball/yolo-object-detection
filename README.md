# YOLO Object Detection

The detection math behind YOLO. Boxes have a score, overlap is IoU, and NMS keeps the stronger box.

People look this up as `yolo object detection github` when they want source code they can run, read, and change.

## Features

- Boxes are x, y, width, height, and score.
- IoU is the overlap ratio.
- NMS drops a weaker box over the cutoff.
- A box with a non-positive size is rejected.

## Quick start

```bash
python yolo_object_detection.py
python test_yolo_object_detection.py
```

## Example

```python
from yolo_object_detection import nms
print(len(nms([(0, 0, 2, 2, 0.9), (0, 0, 2, 2, 0.4)], 0.5)))
```

## How it fits together

nms() is the step you run after a detector emits boxes. Draw the kept boxes on the image.

## Limits

The neural weights are not in this repo. The IoU and NMS code is the part tutorials reimplement.

Python 3.11 or newer. The standard library is the only dependency. This repo does not contain API keys.

## License

MIT

import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import yolo_object_detection as m
class T(unittest.TestCase):
    def test_suppresses(self):
        kept = m.nms([(0, 0, 2, 2, 0.9), (0, 0, 2, 2, 0.4)], 0.5)
        self.assertEqual(len(kept), 1)
    def test_keeps_separate(self):
        kept = m.nms([(0, 0, 1, 1, 0.9), (5, 5, 1, 1, 0.8)], 0.5)
        self.assertEqual(len(kept), 2)
    def test_bad_box(self):
        with self.assertRaises(ValueError):
            m.iou((0, 0, 0, 1, 1), (0, 0, 1, 1, 1))

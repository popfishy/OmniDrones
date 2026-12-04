"""Offline checks for a static exhibit; no simulation or flight data."""

import importlib.util
from pathlib import Path
import unittest


class StaticGateTest(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).with_name("preview_static_gate.py")
        spec = importlib.util.spec_from_file_location("preview_static_gate", path)
        self.assertTrue(path.is_file(), "Static preview module is not implemented")
        self.preview = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.preview)

    def test_layout_dimensions(self):
        self.assertEqual(self.preview.FIELD_SIZE, 30.0)
        self.assertEqual(self.preview.POST_Y, (-3.25, 3.25))
        self.assertEqual(self.preview.POST_RADIUS, 0.25)
        self.assertEqual(self.preview.POST_HEIGHT, 6.0)

    def test_centered_rectangle_fully_passes(self):
        self.assertEqual(self.preview.classify_example(-2.0, 2.0, (-2.0, 2.0)), "passed")

    def test_edge_tangency_counts_as_contact(self):
        self.assertEqual(self.preview.classify_example(-2.0, 2.0, (-2.0, 3.0)), "contact")

    def test_tail_has_not_cleared_the_posts(self):
        self.assertEqual(self.preview.classify_example(-2.0, 0.5, (-2.0, 2.0)), "incomplete")

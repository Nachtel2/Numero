"""The one place manim is imported.

manim reads sys.argv while importing, so our own arguments are hidden from it.
"""
import sys
import warnings

_argv, sys.argv = sys.argv, sys.argv[:1]
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from manimlib import (  # noqa: F401
            Circle, Cone, Cube, Cylinder, Difference, Disk3D, Ellipse, Intersection, Mobject, Polygon, Scene, SGroup, Sphere, Square3D, ThreeDAxes,
            Surface, Torus, Union, VectorField, VMobject,
        )
        from manimlib.constants import FRAME_SHAPE  # noqa: F401
        from manimlib.camera.camera_frame import CameraFrame  # noqa: F401
        from manimlib.window import Window  # noqa: F401
finally:
    sys.argv = _argv

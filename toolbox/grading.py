"""Compatibility shim: toolbox.grading is now naviforge.grading."""
import sys
import naviforge.grading as _mod

sys.modules[__name__] = _mod

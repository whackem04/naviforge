"""Compatibility shim: toolbox.mathgrade is now naviforge.mathgrade."""
import sys
import naviforge.mathgrade as _mod

sys.modules[__name__] = _mod

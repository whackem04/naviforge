"""Compatibility shim: toolbox.paths is now naviforge.paths."""
import sys
import naviforge.paths as _mod

sys.modules[__name__] = _mod

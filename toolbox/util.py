"""Compatibility shim: toolbox.util is now naviforge.util."""
import sys
import naviforge.util as _mod

sys.modules[__name__] = _mod

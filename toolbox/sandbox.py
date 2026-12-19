"""Compatibility shim: toolbox.sandbox is now naviforge.sandbox."""
import sys
import naviforge.sandbox as _mod

sys.modules[__name__] = _mod

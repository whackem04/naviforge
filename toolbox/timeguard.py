"""Compatibility shim: toolbox.timeguard is now naviforge.timeguard."""
import sys
import naviforge.timeguard as _mod

sys.modules[__name__] = _mod

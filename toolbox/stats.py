"""Compatibility shim: toolbox.stats is now naviforge.stats."""
import sys
import naviforge.stats as _mod

sys.modules[__name__] = _mod

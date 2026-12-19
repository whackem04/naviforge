"""Compatibility shim: toolbox.router_split is now naviforge.router_split."""
import sys
import naviforge.router_split as _mod

sys.modules[__name__] = _mod

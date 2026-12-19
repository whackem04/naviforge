"""Compatibility shim: toolbox.router_http is now naviforge.router_http."""
import sys
import naviforge.router_http as _mod

sys.modules[__name__] = _mod

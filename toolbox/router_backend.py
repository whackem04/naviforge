"""Compatibility shim: toolbox.router_backend is now naviforge.router_backend."""
import sys
import naviforge.router_backend as _mod

sys.modules[__name__] = _mod

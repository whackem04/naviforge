"""Compatibility shim: toolbox.gguf is now naviforge.gguf."""
import sys
import naviforge.gguf as _mod

sys.modules[__name__] = _mod

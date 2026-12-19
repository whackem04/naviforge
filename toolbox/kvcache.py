"""Compatibility shim: toolbox.kvcache is now naviforge.kvcache."""
import sys
import naviforge.kvcache as _mod

sys.modules[__name__] = _mod

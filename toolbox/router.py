"""Compatibility shim: toolbox.router is now naviforge.router."""
import sys
import naviforge.router as _mod

if __name__ == "__main__":
    sys.exit(_mod.main(sys.argv[1:]))
else:
    sys.modules[__name__] = _mod

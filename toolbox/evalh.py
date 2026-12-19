"""Compatibility shim: toolbox.evalh is now naviforge.evalh."""
import sys
import naviforge.evalh as _mod

if __name__ == "__main__":
    sys.exit(_mod.main(sys.argv[1:]))
else:
    sys.modules[__name__] = _mod

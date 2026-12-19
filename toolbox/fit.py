"""Compatibility shim: toolbox.fit is now naviforge.fit."""
import sys
import naviforge.fit as _mod

if __name__ == "__main__":
    sys.exit(_mod.main(sys.argv[1:]))
else:
    sys.modules[__name__] = _mod

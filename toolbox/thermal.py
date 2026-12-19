"""Compatibility shim: toolbox.thermal is now naviforge.thermal."""
import sys
import naviforge.thermal as _mod

if __name__ == "__main__":
    sys.exit(_mod.main(sys.argv[1:]))
else:
    sys.modules[__name__] = _mod

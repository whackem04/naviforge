"""Compatibility shim: toolbox.cli is now naviforge.cli."""
import sys
import naviforge.cli as _mod

if __name__ == "__main__":
    sys.exit(_mod.main(sys.argv[1:]))
else:
    sys.modules[__name__] = _mod

"""Compatibility shim: toolbox.build is now naviforge.build."""
import sys
import naviforge.build as _mod

if __name__ == "__main__":
    sys.exit(_mod.main(sys.argv[1:]))
else:
    sys.modules[__name__] = _mod

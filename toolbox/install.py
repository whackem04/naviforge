"""Compatibility shim: toolbox.install is now naviforge.install."""
import sys
import naviforge.install as _mod

if __name__ == "__main__":
    sys.exit(_mod.main(sys.argv[1:]))
else:
    sys.modules[__name__] = _mod

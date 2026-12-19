"""Compatibility shim: toolbox.serve is now naviforge.serve."""
import sys
import naviforge.serve as _mod

if __name__ == "__main__":
    sys.exit(_mod.main(sys.argv[1:]))
else:
    sys.modules[__name__] = _mod

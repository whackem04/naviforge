"""Compatibility shim: toolbox.doctor is now naviforge.doctor."""
import sys
import naviforge.doctor as _mod

if __name__ == "__main__":
    sys.exit(_mod.main(sys.argv[1:]))
else:
    sys.modules[__name__] = _mod

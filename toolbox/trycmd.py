"""Compatibility shim: toolbox.trycmd is now naviforge.trycmd."""
import sys
import naviforge.trycmd as _mod

if __name__ == "__main__":
    sys.exit(_mod.main(sys.argv[1:]))
else:
    sys.modules[__name__] = _mod

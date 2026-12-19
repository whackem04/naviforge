"""r26: a crafted GGUF header made the parser allocate about ten times the file's size.

Every element of an array under the 5,000,000 skip limit became a Python object (an int is 28 bytes plus an 8-byte
list slot for 4 bytes of file), so tbx try / tbx fit on a file the size of a small model could exhaust the RAM of a
box that may also serve models. Expected: long arrays and strings are skipped and recorded as lengths, with a
header-wide budget for the rest."""
import os
import struct
import sys
import tempfile
import tracemalloc

from _fake import REPO, verdict

sys.path.insert(0, str(REPO))
from naviforge import gguf  # noqa: E402

n = 1_000_000
with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as fh:
    fh.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 3))
    elems = struct.pack("<%dI" % n, *range(1000, 1000 + n))
    for i in range(3):
        k = ("x.blob%d" % i).encode()
        fh.write(struct.pack("<Q", len(k)) + k + struct.pack("<I", 9) + struct.pack("<IQ", 4, n) + elems)
try:
    size = os.path.getsize(fh.name)
    tracemalloc.start()
    try:
        gguf.read_header(fh.name)
    except gguf.GGUFError:
        pass
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
finally:
    os.unlink(fh.name)
verdict(peak > 2 * size, "%d MiB header -> %d MiB allocated by the parser (%.1fx)" % (size >> 20, peak >> 20, peak / size))

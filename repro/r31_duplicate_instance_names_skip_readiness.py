"""r31: two preset instances with the same name passed validation, shared a log and skipped a readiness check.

serve.validate() collected instance names but never compared them. Two instances called "gen" (easy to get by
copying an instance block and changing only the port), or "gen a" and "gen_a" once round 11 reduced names to
[A-Za-z0-9._-] for log files, wrote to one run log, and wait_ready() kept only the last URL per name, so tbx serve
could start the router while the other backend was still down. Expected: validate() refuses such names."""
import sys

from _fake import REPO, verdict

sys.path.insert(0, str(REPO))
from naviforge import serve  # noqa: E402


def preset(a, b):
    inst = [{"name": n, "kind": "llama.cpp", "port": p, "model": "m.gguf"} for n, p in ((a, 18080), (b, 18081))]
    return {"name": "p", "instances": inst, "backends": [{"name": "x", "url": "http://127.0.0.1:18080"}]}


class Up:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def opener(url, timeout):
    if ":18080/" in url:
        raise OSError("connection refused")   # the first 'gen' never comes up
    return Up()


class Proc:
    returncode = None

    def poll(self):
        return None


pairs = (("gen", "gen"), ("gen a", "gen_a"))
accepted = [f"{a!r}+{b!r}" for a, b in pairs if not serve.validate(preset(a, b))]
if accepted:
    ready = serve.wait_ready([("gen", "http://127.0.0.1:18080/health"), ("gen", "http://127.0.0.1:18081/health")],
                             [Proc(), Proc()], 2, 0.1, opener=opener)
    verdict(True, f"validate accepted {', '.join(accepted)}; with two 'gen' instances wait_ready returned {ready} "
            "while one of them never answered")
verdict(False, "validate refuses 'gen'+'gen' and 'gen a'+'gen_a', so two instances never share a log or a readiness slot")

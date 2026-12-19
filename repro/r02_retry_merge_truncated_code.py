"""r02: retry mode keeps the truncated code block when the model restarts it on "continue".

A reply cut at max_tokens inside a code block is continued; models usually restart the block. f193bb8 joins
sofar + "\\n" + more, so the first fenced block (what the router's best_of_n test selection and eval_modes grade)
is the cut-off code `return a +`. Expected: the complete function."""
from _fake import backend, chat_reply, post, router, verdict
from toolbox import router as R

F = chr(96) * 3
CUT = F + "python\ndef add(a, b):\n    return a +"
RESTART = F + "python\ndef add(a, b):\n    return a + b\n" + F
replies = iter([chat_reply({"content": CUT}, "length"), chat_reply({"content": RESTART}, "stop")])
u, _ = backend(lambda body: next(replies))
url, _ = router({}, [{"name": "a", "url": u}])
status, _, body = post(url + "/v1/chat/completions",
                       {"tbx_mode": "retry", "max_tokens": 40, "messages": [{"role": "user", "content": "write add"}]})
import json  # noqa: E402
code = R.extract_code(R.message_text(json.loads(body)))
ns: dict = {}
try:
    exec(compile(code, "<repro>", "exec"), ns)   # canned text from this script, not model output
    works = ns["add"](1, 2) == 3
except SyntaxError:
    works = False
verdict(not works, f"code the router would test after retry: {code!r}")

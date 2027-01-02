"""r47: on a split route, a "messages" field that is not a list got Python's own error or went on to a backend.

A split route reads the messages itself (route classification). "messages": true or 5 answered 400 with
"bad request: 'bool' object is not iterable"; a string or an object was read character by character or key by key,
classified as an empty request and sent on to a backend. Expected: 400 "messages must be a list of message
objects" for each of them, and no backend call."""
import json

from _fake import backend, chat_reply, post, router, verdict

calls = []
u, _ = backend(lambda body: chat_reply({"content": "ok"}), record=calls)
url, httpd = router({}, [{"name": "a", "url": u}])
want = (400, {"error": "messages must be a list of message objects"})
bad = []
for value in (True, 5, "x", {"role": "user", "content": "hi"}):
    status, _, text = post(url + "/v1/chat/completions", {"model": "tbx-split", "messages": value})
    try:
        got = (status, json.loads(text))
    except ValueError:
        got = (status, text[:80])
    if got != want:
        bad.append(f"messages={json.dumps(value)} -> {got[0]} {json.dumps(got[1])[:90]}")
httpd.shutdown()
httpd.router.stop()
if calls:
    bad.append(f"the backend got {len(calls)} of these requests")
verdict(bool(bad), "; ".join(bad) if bad else "true, 5, a string and an object: 400 'messages must be a list "
        "of message objects', no backend call")

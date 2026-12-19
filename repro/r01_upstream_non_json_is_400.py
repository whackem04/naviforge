"""r01: a backend that answers 200 with a non-JSON body is reported to the client as 400 "bad request".

Expected: 502 (the backend is at fault). Cause on f193bb8: Backend.post's json.loads raises JSONDecodeError, a
ValueError, and router.error_status maps every ValueError to 400. Clients do not retry 4xx."""
from _fake import backend, post, router, verdict

u, _ = backend(lambda body: (200, b"<html>502 Bad Gateway (proxy)</html>"))
url, _ = router({}, [{"name": "a", "url": u}])
status, _, body = post(url + "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
verdict(status != 502, f"non-JSON upstream reply -> HTTP {status}: {body[:90]}")

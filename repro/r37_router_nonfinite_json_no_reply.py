"""r37: some request bodies made the router close the connection with no HTTP reply (and print a traceback).

Python's json accepts NaN / Infinity and turns 1e400 into inf; int() of that raises OverflowError, which the
request-validation step did not catch (only ValueError and RequestRejected). "tbx_n": 1e400 or Infinity, or
"max_tokens": 1e400 on a split route, escaped the handler: socketserver printed a traceback and the client saw
RemoteDisconnected (an OpenAI client retries that). A body nested deeper than the parser's recursion limit did the
same with RecursionError, and "messages": true on a split route with TypeError. Expected: a 400 for each."""
import http.client

from _fake import backend, chat_reply, router, verdict

u, _ = backend(lambda body: chat_reply({"content": "4"}))
url, httpd = router({}, [{"name": "a", "url": u}])
port = int(url.rsplit(":", 1)[1])
MSGS = '[{"role": "user", "content": "solve 2+2"}]'
cases = {
    "tbx_n 1e400": '{"model": "tbx-best_of_n", "tbx_n": 1e400, "messages": %s}' % MSGS,
    "tbx_n Infinity": '{"model": "tbx-best_of_n", "tbx_n": Infinity, "messages": %s}' % MSGS,
    "split max_tokens 1e400": '{"model": "tbx-split", "max_tokens": 1e400, "messages": %s}' % MSGS,
    "retry max_tokens 1e400": '{"model": "tbx-retry", "max_tokens": 1e400, "messages": %s}' % MSGS,
    "split messages true": '{"model": "tbx-split", "messages": true}',
    "100k nested arrays": "[" * 100_000 + "]" * 100_000,
}
got = {}
for name, payload in cases.items():
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    try:
        c.request("POST", "/v1/chat/completions", body=payload.encode(), headers={"Content-Type": "application/json"})
        got[name] = str(c.getresponse().status)
    except (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError):
        got[name] = "no reply"
    finally:
        c.close()
httpd.shutdown()
httpd.router.stop()
bad = {k: v for k, v in got.items() if v != "400"}
verdict(bool(bad), ("not a 400: " + ", ".join(f"{k} -> {v}" for k, v in bad.items())) if bad
        else f"all {len(cases)} malformed bodies get 400 (none closes the connection without a reply)")

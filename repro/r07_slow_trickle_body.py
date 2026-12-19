"""r07: router.read_timeout does not bound a slow-trickle request body (slowloris).

read_timeout is set as the handler's socket timeout, which limits each recv(), not the whole request. A client
that sends one body byte just inside the timeout keeps its connection and handler thread for as long as it likes
(an 8 MiB max body at that rate is weeks), and ThreadingHTTPServer starts an unbounded thread per connection.
Expected: the router gives up on a request body that is not complete within roughly read_timeout.

This uses read_timeout = 1 s and trickles 1 byte every 0.5 s for 8 s (8x the timeout)."""
import select
import socket
import time

from _fake import backend, chat_reply, router, verdict

READ_TIMEOUT, STEP, DURATION = 1.0, 0.5, 8.0
u, _ = backend(lambda body: chat_reply({"content": "hi"}))
url, _ = router({"read_timeout": READ_TIMEOUT}, [{"name": "a", "url": u}])
host, port = url.split("//")[1].split(":")
s = socket.create_connection((host, int(port)), timeout=5)
s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
          b"Content-Length: 1000\r\n\r\n")
t0 = time.time()
closed_after = None
while time.time() - t0 < DURATION:
    try:
        s.sendall(b" ")
    except OSError:
        closed_after = time.time() - t0
        break
    readable, _, _ = select.select([s], [], [], STEP)
    if readable:   # server answered or closed: it gave up on us
        closed_after = time.time() - t0
        break
s.close()
held = closed_after is None or closed_after > READ_TIMEOUT * 3
verdict(held, f"read_timeout={READ_TIMEOUT:g}s; trickling client "
              + (f"still connected after {DURATION:g}s" if closed_after is None else f"dropped after {closed_after:.1f}s"))

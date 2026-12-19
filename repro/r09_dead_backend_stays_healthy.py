"""r09: a backend that dies keeps receiving requests while a healthy one sits idle.

Backend.post sets last_busy_end even when the request failed, and Backend.check treats "busy within the last 10 s"
as healthy, so a crashed backend is never marked down by its own connection errors. pick() keeps choosing it
(lowest inflight), and every request in that window fails although another backend is healthy.
Expected: after a backend refuses a connection, the following requests go to the healthy backend."""
import socket
import time

from _fake import backend, chat_reply, post, router, verdict

dying_url, dying = backend(lambda body: chat_reply({"content": "from A"}))
alive_url, _ = backend(lambda body: chat_reply({"content": "from B"}))
url, httpd = router({"health_interval": 60}, [{"name": "A", "url": dying_url}, {"name": "B", "url": alive_url}])
# The health thread runs one check_all() right after start and then sleeps 60 s. Let that first round finish
# before A dies; otherwise it can mark A down by itself and hide the bug (a false "fixed").
time.sleep(1.0)
assert all(b.healthy for b in httpd.router.backends), "both backends should start healthy"

# A crashes: stop serving and keep its port bound but not listening, so connections are refused
port = dying.server_address[1]
dying.shutdown()
dying.server_close()
hold = socket.socket()
hold.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)   # the old listener's port may be in TIME_WAIT
hold.bind(("127.0.0.1", port))

statuses = [post(url + "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})[0] for _ in range(4)]
hold.close()
# the first request may fail (it found out A is dead); the rest must go to B
verdict(any(s != 200 for s in statuses[1:]), f"statuses after A died: {statuses}; "
        f"A healthy={httpd.router.backends[0].healthy}")

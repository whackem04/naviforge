"""r43: a Content-Length of more than 4,300 digits closed the connection with no reply and a traceback.

The router checked that Content-Length is all ASCII digits, then called int() on it. Python refuses to convert a
string of more than 4,300 digits (leading zeros count), so the ValueError escaped the handler: no status, a
traceback on the router's stderr. Expected: 413 for a length that large, and leading zeros in front of a small
length still accepted (RFC 9110 allows them)."""
import socket

from _fake import backend, chat_reply, router, verdict

u, _ = backend(lambda body: chat_reply({"content": "ok"}))
url, httpd = router({}, [{"name": "a", "url": u}])
port = int(url.rsplit(":", 1)[1])


def status_for(length: str) -> str:
    s = socket.create_connection(("127.0.0.1", port), timeout=20)
    try:
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                  b"Content-Length: " + length.encode() + b"\r\n\r\n{}")
        data = b""
        while True:
            chunk = s.recv(65536)
            if not chunk:
                break
            data += chunk
    finally:
        s.close()
    return data.split(b" ", 2)[1].decode() if data else "no reply"


got = {"5000 nines": status_for("9" * 5000), "5000 zeros then 2": status_for("0" * 5000 + "2")}
httpd.shutdown()
httpd.router.stop()
want = {"5000 nines": "413", "5000 zeros then 2": "200"}
bad = {k: v for k, v in got.items() if v != want[k]}
verdict(bool(bad), ", ".join(f"Content-Length of {k} -> {v} (want {want[k]})" for k, v in bad.items()) if bad
        else "5000-digit Content-Length -> 413; leading zeros before a small length -> 200")

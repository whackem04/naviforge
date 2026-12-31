"""r48: a backend that closed the connection without a reply got the client a 500 "router error".

urllib wraps only the errors raised while a request is sent. A backend that takes the request and then closes the
connection (it crashed or restarted) raises http.client.RemoteDisconnected unwrapped, and the router mapped that to
500 "router error: RemoteDisconnected: ...", its status for a bug in the router itself. Expected: 502, as for every
other backend failure."""
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from _fake import post, router, verdict


class Drop(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.close_connection = True   # no status line: the router sees the connection close


srv = ThreadingHTTPServer(("127.0.0.1", 0), Drop)
threading.Thread(target=srv.serve_forever, daemon=True).start()
url, httpd = router({}, [{"name": "a", "url": f"http://127.0.0.1:{srv.server_address[1]}"}])
status, _, text = post(url + "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
httpd.shutdown()
httpd.router.stop()
srv.shutdown()
verdict(status != 502, f"backend closed the connection without a reply -> HTTP {status} {text.strip()[:110]}")

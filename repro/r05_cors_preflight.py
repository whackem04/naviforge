"""r05: router.allowed_origins does not let a browser call the router.

A browser sends a CORS preflight (OPTIONS) before a JSON POST and needs Access-Control-Allow-Origin on both the
preflight and the POST. f193bb8 has no do_OPTIONS (501) and sends no CORS headers, so an allowlisted origin still
cannot use it; only clients that skip preflight (curl, urllib) get through.
Expected: preflight from an allowed origin -> 2xx with ACAO = origin and content-type allowed; POST carries ACAO;
a preflight from a non-allowed origin gets no ACAO."""
from _fake import backend, chat_reply, post, router, verdict

ALLOWED, OTHER = "http://localhost:3000", "https://evil.example"
u, _ = backend(lambda body: chat_reply({"content": "hi"}))
url, _ = router({"allowed_origins": [ALLOWED]}, [{"name": "a", "url": u}])
ep = url + "/v1/chat/completions"
pre = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type, authorization"}
st_ok, h_ok, _ = post(ep, None, {"Origin": ALLOWED, **pre}, method="OPTIONS")
st_bad, h_bad, _ = post(ep, None, {"Origin": OTHER, **pre}, method="OPTIONS")
st_post, h_post, _ = post(ep, {"messages": [{"role": "user", "content": "hi"}]}, {"Origin": ALLOWED})
lower = {k.lower(): v for k, v in h_ok.items()}
ok = (200 <= st_ok < 300 and lower.get("access-control-allow-origin") == ALLOWED
      and "content-type" in lower.get("access-control-allow-headers", "").lower()
      and {k.lower(): v for k, v in h_post.items()}.get("access-control-allow-origin") == ALLOWED
      and "access-control-allow-origin" not in {k.lower() for k in h_bad})
verdict(not ok, f"preflight from allowed origin -> {st_ok}, ACAO={lower.get('access-control-allow-origin')}; "
                f"POST {st_post} ACAO={dict((k.lower(), v) for k, v in h_post.items()).get('access-control-allow-origin')}")

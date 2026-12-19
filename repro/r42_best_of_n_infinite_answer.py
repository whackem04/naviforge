"""r42: one best_of_n sample answering "infinity" turned the whole request into a 500.

The vote normalises each answer with grading.normalise: float("infinity") is inf, and int(inf) raised
OverflowError, which reached the router's catch-all as "router error: OverflowError: cannot convert float infinity to
integer". Three samples saying 4 and one saying infinity should return the majority, 4. tbx eval counted the same
answer as a failed request (exit 3, "the accuracy is not the model's") instead of a wrong answer."""
import itertools
import json

from _fake import backend, chat_reply, post, router, verdict

answers = itertools.cycle(["Answer: 4", "Answer: 4", "Answer: 4", "Answer: infinity"])
u, _ = backend(lambda body: chat_reply({"content": next(answers)}))
url, httpd = router({}, [{"name": "a", "url": u}])
status, _, text = post(url + "/v1/chat/completions",
                       {"model": "tbx-best_of_n", "tbx_n": 4, "messages": [{"role": "user", "content": "2+2?"}]})
httpd.shutdown()
httpd.router.stop()
try:
    content = json.loads(text)["choices"][0]["message"]["content"]
except (ValueError, KeyError, IndexError, TypeError):
    content = None
verdict(status != 200 or content != "Answer: 4",
        f"samples 4, 4, 4, infinity -> HTTP {status}: {text[:100]}" if status != 200 or content != "Answer: 4"
        else "samples 4, 4, 4, infinity -> 200 with the majority answer 4")

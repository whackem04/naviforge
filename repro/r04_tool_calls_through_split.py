"""r04: tool calls through split mode are judged, regenerated, and lost when streamed.

A request with `tools` goes to the split "code" route (retry_verifier). The judge sees the tool call's empty
content, fails it, and the generator is asked again: 3 generator + 3 judge calls for one tool call. With
stream=true, the single-chunk SSE wrapper drops tool_calls and hard-codes finish_reason "stop".
Expected: 1 generator call, 0 judge calls, tool_calls present in the streamed chunk."""
import json

from _fake import backend, chat_reply, is_judge, post, router, verdict

calls = {"gen": 0, "judge": 0}
TOOL = {"id": "call_1", "type": "function", "function": {"name": "get_quote", "arguments": "{}"}}


def reply(body):
    if is_judge(body):
        calls["judge"] += 1
        return chat_reply({"content": "No answer was given.\nVERDICT: FAIL"})
    calls["gen"] += 1
    return chat_reply({"content": None, "tool_calls": [TOOL]}, "tool_calls")


g, _ = backend(reply)
j, _ = backend(reply)
url, _ = router({"default_mode": "split"}, [{"name": "gen", "url": g}, {"name": "judge", "url": j, "role": "judge"}])
req = {"messages": [{"role": "user", "content": "price of X?"}], "tools": [{"type": "function", "function": {"name": "get_quote"}}]}
post(url + "/v1/chat/completions", req)
first = dict(calls)
_, _, sse = post(url + "/v1/chat/completions", {**req, "stream": True})
chunk = json.loads(sse.split("data: ", 2)[1].split("\n\n")[0])
delta = chunk["choices"][0]["delta"]
bug = first != {"gen": 1, "judge": 0} or "tool_calls" not in delta
verdict(bug, f"one tool call cost {first['gen']} generator + {first['judge']} judge calls; "
             f"streamed chunk has tool_calls: {'tool_calls' in delta}, finish_reason: {chunk['choices'][0]['finish_reason']}")

"""r03: the verifier's judge never sees the end of a long prompt.

_verifier and _judge_pick send json.dumps(messages)[:20000] to the judge. In long-context prompts the question is
usually last, so the judge verifies an answer to a question it cannot see. Expected: the end of the prompt
reaches the judge."""
from _fake import backend, chat_reply, is_judge, post, router, verdict

judge_requests: list = []


def reply(body):
    if is_judge(body):
        judge_requests.append(body)
        return chat_reply({"content": "looks fine\nVERDICT: PASS"})
    return chat_reply({"content": "Answer: 4417229"})


g, _ = backend(reply)
j, _ = backend(reply)
url, _ = router({}, [{"name": "gen", "url": g}, {"name": "judge", "url": j, "role": "judge"}])
doc = "The ledger lists every pallet. " * 2000 + "\nQUESTION: what is the 7-digit code hidden above?"
post(url + "/v1/chat/completions", {"tbx_mode": "verifier", "messages": [{"role": "user", "content": doc}]})
seen = judge_requests[0]["messages"][1]["content"] if judge_requests else ""
verdict("QUESTION: what is the 7-digit code" not in seen,
        f"prompt {len(doc)} chars; judge received {len(seen)} chars; question at the end visible: "
        f"{'QUESTION:' in seen}")

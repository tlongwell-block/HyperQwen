"""Four concurrent synthetic requests against a local Qwen4 server."""

import concurrent.futures
import json
import statistics
import threading
import time
import urllib.request

PROMPTS = (
    "Explain in detail how a rainbow forms.",
    "Write a Python function to merge sorted iterators and explain it.",
    "Tell a story about a ship that sails through clouds.",
    "Prove that the sum of the first n odd numbers equals n squared.",
)


def batch(length):
    barrier = threading.Barrier(len(PROMPTS))

    def generate(i):
        body = dict(
            model="qwen4",
            messages=[dict(role="user", content=PROMPTS[i])],
            chat_template_kwargs=dict(reasoning_effort="low"),
            max_tokens=length,
            min_tokens=length,
            ignore_eos=True,
            seed=42 + i,
            temperature=0.7,
            top_k=20,
            top_p=0.8,
            stream=True,
            stream_options=dict(include_usage=True),
        )
        request = urllib.request.Request(
            "http://127.0.0.1:8000/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        barrier.wait()
        start = time.monotonic()
        first = None
        usage = None
        reasoning = answer = 0
        with urllib.request.urlopen(request, timeout=300) as response:
            for line in response:
                if not line.startswith(b"data: {"):
                    continue
                event = json.loads(line[6:])
                usage = event.get("usage") or usage
                for choice in event["choices"]:
                    delta = choice["delta"]
                    reasoning += len(
                        delta.get("reasoning") or delta.get("reasoning_content") or ""
                    )
                    answer += len(delta.get("content") or "")
                    if first is None and reasoning + answer:
                        first = time.monotonic()
        assert usage and usage["completion_tokens"] == length and first is not None
        return start, first, time.monotonic(), reasoning, answer

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(generate, range(4)))
    starts, firsts, ends, _, _ = zip(*rows)
    assert max(firsts) < min(ends)
    return dict(
        rows=rows,
        tokens=length,
        overall=4 * length / (max(ends) - min(starts)),
        decode=4 * (length - 1) / (max(ends) - min(firsts)),
    )


if __name__ == "__main__":
    print(json.dumps(batch(32)), flush=True)
    rounds = []
    for _ in range(3):
        result = batch(256)
        print(json.dumps(result), flush=True)
        rounds.append(result["decode"])
    print(json.dumps(dict(median_decode=statistics.median(rounds))))

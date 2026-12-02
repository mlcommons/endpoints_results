"""The output check of a benchmark run: greedy completions of fixed prompts, compared between runs.

A throughput benchmark cannot tell a wrong kernel from a fast one (random tokens, EOS ignored, or a run capped before
its accuracy is computed); these answers can. A correct patch keeps them (nearly) identical: greedy decoding drifts a
little with any change of summation order, a wrong kernel changes the text at once.

Standard library only (Python 3.8+), so the MLPerf harness script runs it with the host's python3:

    python3 src/benchmarking/probe.py MODEL PORT OUT.json
"""
import json
import sys
import urllib.request

PROBE_PROMPTS = [
    "The capital of France is",
    "Write the numbers from one to twenty in words, separated by commas:",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Translate to German: The weather is nice today and we are going for a walk.",
    "Q: A train travels 60 km in 45 minutes. What is its average speed in km/h?\nA:",
    "List the planets of the solar system in order from the Sun:",
    "The chemical formula of water is",
    "Explain in one paragraph why the sky is blue.",
]
PROBE_TOKENS = 64


def probe(model, port, out_path, host="127.0.0.1"):
    """Greedy completions of PROBE_PROMPTS (temperature 0), written to out_path (probe.json)."""
    answers = []
    for prompt in PROBE_PROMPTS:
        body = json.dumps({"model": model, "prompt": prompt, "max_tokens": PROBE_TOKENS, "temperature": 0}).encode()
        req = urllib.request.Request(f"http://{host}:{port}/v1/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            answers.append(json.load(r)["choices"][0]["text"])
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"max_tokens": PROBE_TOKENS, "prompts": PROBE_PROMPTS, "answers": answers}, f, indent=1)
    return answers


def agreement(a_path, b_path):
    """Mean share of each answer two probe.json files have in common from the start, of the shorter one (1.0: one is
    the start of the other, or both are empty). Greedy decoding drifts a little: one run stops where another goes on,
    or picks another first word ("1, 2" / "one, two"); a broken kernel disagrees at once on every prompt."""
    with open(a_path, encoding="utf-8") as f:
        a = json.load(f)["answers"]
    with open(b_path, encoding="utf-8") as f:
        b = json.load(f)["answers"]
    shares = []
    for x, y in zip(a, b):
        n = 0
        while n < min(len(x), len(y)) and x[n] == y[n]:
            n += 1
        shares.append(n / min(len(x), len(y)) if min(len(x), len(y)) else float(len(x) == len(y)))
    return sum(shares) / len(shares) if shares else None


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    probe(sys.argv[1], int(sys.argv[2]), sys.argv[3])

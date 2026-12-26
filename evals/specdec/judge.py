#!/usr/bin/env python3
"""Blind pairwise judging of the creative answers: each speculative answer against the baseline's,
in both orders so that a preference for the first position cancels out. 50% means no difference.

Needs a local llama-server with the judge model, e.g.
    llama-server -m <target.gguf> --port 8089 -c 4096 -np 1 -ngl 99 --jinja
Usage: python3 -I judge.py <results.jsonl> [k,k]   (default 8,a8; writes judge_scores.json)
"""
import json, pathlib, sys, urllib.request

URL = "http://127.0.0.1:8089/v1/chat/completions"


def ask(prompt):
    body = dict(messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=4,
                chat_template_kwargs={"enable_thinking": False})
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        reply = json.load(r)["choices"][0]["message"]["content"].strip().upper()
    return reply[:1] if reply[:1] in ("A", "B") else None


def main(results, configs="8,a8"):
    results = pathlib.Path(results)
    rows = []
    for line in results.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    prompts = {}
    for line in results.with_name("prompts.jsonl").read_text().splitlines():
        p = json.loads(line)
        prompts[p["id"]] = p["prompt"]
    creative = {(r["id"], str(r["k"])): r["text"] for r in rows
                if r["workload"] == "creative" and r["k"] != "reference"}
    out = results.with_name("judge_scores.json")
    scores = json.loads(out.read_text()) if out.exists() else {}
    for k in configs.split(","):
        votes = scores.setdefault(k, {})
        for (pid, config), text in creative.items():
            base = creative.get((pid, "0"))
            if config != k or base is None:
                continue
            for first in ("spec", "base"):
                key = f"{pid}|{first}"
                if key in votes:
                    continue
                a, b = (text, base) if first == "spec" else (base, text)
                reply = ask(f"Task: {prompts[pid]}\n\nResponse A:\n{a}\n\nResponse B:\n{b}\n\n"
                            "Which response is the better piece of writing? Reply with only A or B.")
                if reply is None:
                    continue
                votes[key] = float((reply == "A") == (first == "spec"))
                out.write_text(json.dumps(scores, indent=1))
                print(f"k={k} {pid} {first} first: {votes[key]:.0f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])

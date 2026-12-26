#!/usr/bin/env python3
"""Runs each code answer against its HumanEval test inside a locked-down Apple container (`brew install
container`, then `container system start`).

Usage: python3 -I score_code.py <results.jsonl>   (prompts.jsonl is read from, and
code_scores.json written to, the results file's directory)
Model output is untrusted code: it only ever runs in the container, never on this machine.
"""
import json, pathlib, re, subprocess, sys, uuid

IMAGE = "python:3.12-slim"


def passes(program):
    """Each run is its own lightweight VM: no network, read-only root, no capabilities, non-root."""
    name = f"specdec-{uuid.uuid4().hex[:12]}"
    cmd = ["container", "run", "--rm", "-i", "--name", name, "--network", "none", "--read-only",
           "--memory", "512m", "--cpus", "1", "--ulimit", "nproc=64", "--cap-drop", "ALL",
           "--user", "65534:65534", IMAGE, "python", "-I", "-"]
    try:
        r = subprocess.run(cmd, input=program.encode(), capture_output=True, timeout=30)
    except subprocess.TimeoutExpired:
        subprocess.run(["container", "kill", name], capture_output=True)
        return False
    return r.returncode == 0


def check_sandbox():
    """A broken runtime would look like every answer failing, and an open one is unsafe."""
    checks = [
        ("a passing program runs", "print(1)", True),
        ("a failing program fails", "assert False", False),
        ("the network is unreachable",
         "import socket; socket.create_connection(('1.1.1.1', 443), timeout=5)", False),
        ("the root filesystem is read-only", "open('/opt/x', 'w')", False),
    ]
    for what, program, want in checks:
        if passes(program) != want:
            sys.exit(f"sandbox check failed: {what}; no model code was run")


def read_rows(path):
    """An interrupted run can leave half a line; skip it."""
    for line in path.read_text().splitlines():
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            pass


def main(results):
    results = pathlib.Path(results)
    lines = results.with_name("prompts.jsonl").read_text().splitlines()
    prompts = {p["id"]: p for p in map(json.loads, lines)}
    check_sandbox()
    scores, cache = {}, {}
    for r in read_rows(results):
        if r["workload"] != "code" or r["k"] == "reference":
            continue
        p = prompts[r["id"]]
        m = re.search(r"```(?:python)?\s*\n(.*?)(?:```|\Z)", r["text"], re.S)
        code = m.group(1) if m else r["text"]
        program = f"{code}\n\n{p['test']}\n\ncheck({p['entry_point']})\n"
        if program not in cache:
            cache[program] = passes(program)
        scores[f"{r['id']}|{r['k']}"] = cache[program]
    out = results.with_name("code_scores.json")
    out.write_text(json.dumps(scores, indent=1))
    print(f"{sum(scores.values())}/{len(scores)} passed -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])

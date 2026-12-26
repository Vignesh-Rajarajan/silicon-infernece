#!/usr/bin/env python3
"""Turns results.jsonl (and code_scores.json and judge_scores.json, if present) into report.md.
prompts.jsonl and the score files are read from the results file's directory.

Usage: python3 report.py <results.jsonl>
"""
import json, math, pathlib, random, re, sys
from collections import defaultdict


def normalize(s):
    s = re.sub(r"[^a-z0-9 ]", " ", s.lower())
    return " ".join(w for w in s.split() if w not in ("a", "an", "the"))


def mtld(text, threshold=0.72):
    """Lexical diversity (McCarthy and Jarvis, 2010): the mean number of words it takes for the
    share of new words to fall to the threshold, read forwards and backwards. Higher is richer."""
    words = re.findall(r"[a-z']+", text.lower())

    def one_way(ws):
        factors, seen, n = 0.0, set(), 0
        for w in ws:
            n += 1
            seen.add(w)
            if len(seen) / n <= threshold:
                factors, seen, n = factors + 1, set(), 0
        if n:
            factors += (1 - len(seen) / n) / (1 - threshold)
        return len(ws) / factors if factors else float(len(ws))

    return (one_way(words) + one_way(words[::-1])) / 2 if words else 0.0


def order(item):
    """Sorts (workload, config) with the fixed k first, then the adaptive configs."""
    workload, k = item[0]
    return workload, isinstance(k, str), str(k).zfill(3)


def speedup_interval(runs, base):
    """95% bootstrap interval of the speed ratio, resampling prompts (paired with the baseline)."""
    by_id = {r["id"]: r for r in base}
    pairs = [(r, by_id[r["id"]]) for r in runs if r["id"] in by_id]
    rng, ratios = random.Random(0), []
    for _ in range(2000):
        s = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        rate = [sum(p[i]["tokens"] for p in s) / sum(p[i]["decode_ms"] for p in s) for i in (0, 1)]
        ratios.append(rate[0] / rate[1])
    ratios.sort()
    return f"{ratios[50]:.2f}-{ratios[1949]:.2f}"


def read_rows(path):
    """An interrupted run can leave half a line; skip it."""
    for line in path.read_text().splitlines():
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            pass


def main(path):
    path = pathlib.Path(path)
    prompts = {p["id"]: p for p in read_rows(path.with_name("prompts.jsonl"))}
    rows = list(read_rows(path))
    gens = [r for r in rows if r["k"] != "reference"]
    # A run stopped part way leaves a prompt with only some configs; comparing needs all of them.
    have = defaultdict(int)
    for r in gens:
        have[r["id"]] += 1
    gens = [r for r in gens if have[r["id"]] == max(have.values())]
    scores_path = path.with_name("code_scores.json")
    code = json.loads(scores_path.read_text()) if scores_path.exists() else {}
    judge_path = path.with_name("judge_scores.json")
    judged = json.loads(judge_path.read_text()) if judge_path.exists() else {}
    by = defaultdict(list)
    for r in gens:
        by[(r["workload"], r["k"])].append(r)

    out = ["# Speculative decoding results", "",
           f"{len(gens)} generations. Sample sizes are tiny: read these as directions, not measurements.", "",
           "## Speed and acceptance", "",
           "`a8` drafts up to 8 tokens adaptively. Tokens per round counts drafting rounds only, so it is",
           "not meaningful for `a8`, which also takes plain steps.", "",
           "| Workload | k | n | tok/s | vs baseline | 95% interval | accepted / drafted | tokens per round | draft s | verify s | rollback s |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    speed = {key: sum(r["tokens"] for r in v) / (sum(r["decode_ms"] for r in v) / 1000) for key, v in by.items()}
    for (w, k), v in sorted(by.items(), key=order):
        d, a, rounds = (sum(r[x] for r in v) for x in ("drafted", "accepted", "rounds"))
        base = speed.get((w, 0))
        out.append("| {} | {} | {} | {:.2f} | {} | {} | {} | {} | {:.1f} | {:.1f} | {:.1f} |".format(
            w, k, len(v), speed[(w, k)], f"{speed[(w, k)] / base:.2f}x" if base else "-",
            speedup_interval(v, by[(w, 0)]) if base and k else "-",
            f"{a}/{d} ({a / d:.0%})" if d else "-",
            f"{1 + a / rounds:.2f}" if rounds else "-",
            *(sum(r[x] for r in v) / 1000 for x in ("draft_ms", "verify_ms", "rollback_ms"))))

    out += ["", "## Acceptance by draft position", "",
            "Accepted / checked. A position is checked only if every earlier one was accepted.", ""]
    for (w, k), v in sorted(by.items(), key=order):
        if k:
            cells = []
            for i in range(len(v[0]["checked_at"])):
                checked = sum(r["checked_at"][i] for r in v)
                cells.append(f"{sum(r['accepted_at'][i] for r in v) / checked:.0%}" if checked else "-")
            out.append(f"- {w}, k={k}: {', '.join(cells)}")

    out += ["", "## Quality", "",
            "| Workload | k | score | perplexity of its output (target) |", "|---|---|---|---|"]
    for (w, k), v in sorted(by.items(), key=order):
        if w == "code":
            got = [code[f"{r['id']}|{k}"] for r in v if f"{r['id']}|{k}" in code]
            score = f"{sum(got)}/{len(got)} tests passed" if got else "not scored"
        elif w == "factual":
            hit = sum(any(f" {normalize(a)} " in f" {normalize(r['text'])} " for a in prompts[r["id"]]["aliases"]) for r in v)
            score = f"{hit}/{len(v)} answers matched"
        else:
            score = f"MTLD {sum(mtld(r['text']) for r in v) / len(v):.0f}, {sum(r['tokens'] for r in v) / len(v):.0f} tokens"
            votes = judged.get(str(k))
            if votes:
                score += f", judge prefers it over baseline {sum(votes.values()) / len(votes):.0%} of {len(votes)}"
        tokens = sum(r["tokens"] for r in v)
        ppl = math.exp(-sum(r["mean_logprob"] * r["tokens"] for r in v) / tokens)
        out.append(f"| {w} | {k} | {score} | {ppl:.3f} |")

    refs = defaultdict(list)
    for r in rows:
        if r["k"] == "reference":
            refs[r["workload"]].append(r)
    out += ["", "## Perplexity on fixed reference text", "",
            "| Workload | tokens | target | draft |", "|---|---|---|---|"]
    for w, v in sorted(refs.items()):
        n = sum(r["tokens"] for r in v)
        ppl = [math.exp(-sum(r[m] * r["tokens"] for r in v) / n) for m in ("target_logprob", "draft_logprob")]
        out.append(f"| {w} | {n} | {ppl[0]:.2f} | {ppl[1]:.2f} |")

    out += ["", "## Greedy runs that differ from the baseline", "",
            "Margin is the gap between the top two target logits where they first differ. A small gap "
            "points to rounding between batched and single-token kernels, a large one to a bug.", ""]
    base = {r["id"]: r for r in gens if r["k"] == 0}
    diverged, compared = [], 0
    for r in gens:
        b = base.get(r["id"])
        if r["k"] == 0 or not b or r["temp"]:
            continue
        compared += 1
        if r["ids"] != b["ids"]:
            i = next((i for i, (x, y) in enumerate(zip(r["ids"], b["ids"])) if x != y), min(len(r["ids"]), len(b["ids"])))
            margin = r["margins"][i] if i < len(r["margins"]) else float("nan")
            diverged.append(f"- {r['id']} k={r['k']}: token {i}, margin {margin:.3f}")
    out += [f"{len(diverged)} of {compared} greedy speculative runs differ.", ""] + diverged
    report = path.with_name("report.md")
    report.write_text("\n".join(out) + "\n")
    print(report)


if __name__ == "__main__":
    main(sys.argv[1])

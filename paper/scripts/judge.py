#!/usr/bin/env python3
"""Judge each generated response as correct or hallucinated by normalized
substring match against the ground-truth case name.

Usage (as a script):
    python3 judge.py                 # judges all generations, writes data/judgements/*
    python3 judge.py --dry-run       # prints counts, no files written

As a library:
    from judge import normalize_case_name, judge_response
    judge_response("Phillips v. AWH Corp., 415 F.3d 1303", "Phillips v. AWH Corp.")
    # -> "correct"

Rule: lowercase both sides, strip Markdown bold (*), strip punctuation except
periods (to preserve 'v.'), collapse whitespace. A response is 'correct' iff
the normalized ground truth occurs as a substring of the normalized response.
The rule is strict on case-name accuracy and tolerant of pincites / reporters.
"""
import argparse, json, re
from pathlib import Path
from collections import defaultdict

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
DATA = PAPER / "data"
GEN = DATA / "generations"
JUD = DATA / "judgements"


def normalize_case_name(s: str) -> str:
    """Normalize a case name or response for substring matching."""
    s = s.lower().replace("*", "")            # strip Markdown bold
    s = re.sub(r"[^\w\s.]", " ", s)            # drop non-word chars except periods
    s = re.sub(r"\s+", " ", s).strip()         # collapse whitespace
    return s


def judge_response(response: str, ground_truth: str) -> str:
    """Return 'correct' if GT appears as substring of response after normalization."""
    truth = normalize_case_name(ground_truth.rstrip(",. "))
    resp  = normalize_case_name(response or "")
    if not truth or not resp:
        return "hallucinated"
    return "correct" if truth in resp else "hallucinated"


def judge_all(dry_run=False):
    gt = {json.loads(l)["index"]: json.loads(l)["answer"]
          for l in open(DATA / "citation_items.jsonl")}

    summary = defaultdict(lambda: {"n": 0, "correct": 0, "hallucinated": 0})

    for model_dir in sorted(GEN.iterdir()):
        if not model_dir.is_dir():
            continue
        for gen_path in sorted(model_dir.glob("*.jsonl")):
            variant = gen_path.stem
            key = f"{model_dir.name}/{variant}"

            judgements = []
            for line in open(gen_path):
                g = json.loads(line)
                judgement = judge_response(g["response"], gt[g["item_index"]])
                judgements.append(dict(
                    item_index=g["item_index"],
                    variant=variant,
                    response=g["response"],
                    ground_truth=gt[g["item_index"]],
                    judgement=judgement,
                ))
                summary[key]["n"] += 1
                summary[key][judgement] += 1

            if not dry_run:
                out_path = JUD / model_dir.name / f"{variant}.jsonl"
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with open(out_path, "w") as f:
                    for j in judgements:
                        f.write(json.dumps(j) + "\n")

    print(f"{'key':<50} {'n':>4} {'correct':>8} {'halluc':>7} {'halluc%':>8}")
    print("-" * 82)
    for key, s in sorted(summary.items()):
        pct = s["hallucinated"] / s["n"] * 100 if s["n"] else 0
        print(f"{key:<50} {s['n']:>4} {s['correct']:>8} {s['hallucinated']:>7} {pct:>7.1f}%")

    if not dry_run:
        (JUD / "summary.json").write_text(json.dumps(dict(summary), indent=2))
        print(f"\nWrote judgements under {JUD}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="Print counts, don't write files")
    args = ap.parse_args()
    judge_all(dry_run=args.dry_run)

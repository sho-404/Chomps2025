"""Attribute judge errors to the retrieval stage or to the judge, test split.

For each (lang, condition in pseudo_rag/bm25_k3/dense_k3) it joins the gpt-5-mini
single-judge consensus vote (majority over repeats) with the consolidated Claude
grades of the same context (chomps.grades) and classifies every item as:

  correct            judge consensus equals gold
  retrieval_failure  judge wrong and the graders found the context insufficient
  judge_failure      judge wrong, context sufficient, and the graders' own verdict
                     from that context equals gold (so the evidence was there)
  label_or_ambiguous judge wrong, context sufficient, and the graders also
                     disagree with gold (judge and graders agree with each other)

Writes ../results/tables/error_attribution.csv and prints up to --examples items
per category for the qualitative error analysis (index, question, answer, context head).

It also writes code/results/tables/grader_gold_direction.csv: on the test split, over the
items whose pseudo-RAG span the graders found sufficient, how many grader verdicts that
contradict the gold label are answers the annotators accepted (gold "no mistake", graded
"incorrect") and how many are answers the annotators rejected (gold "mistake", graded
"correct"). That count reads only the stored grades files; `--direction-only` writes it
without loading any judge votes or contexts.
"""
import argparse
import csv
import json
from collections import Counter

from . import config, data, judge, metrics, retrieval

CONDS = ("pseudo_rag", "bm25_k3", "dense_k3")
DIRECTION_OUT = config.CODE_ROOT / "results" / "tables" / "grader_gold_direction.csv"
DIRECTION_COLUMNS = ["lang", "condition", "n", "sufficient", "disagree",
                     "gold_n_graded_incorrect", "gold_y_graded_correct", "pct_gold_n_graded_incorrect"]


def classify(gold, vote, grade):
    pred = 1 if vote == "y" else 0
    if pred == gold:
        return "correct"
    if not grade["sufficient"]:
        return "retrieval_failure"
    gv = {"incorrect": 1, "correct": 0}.get(grade["verdict"])
    if gv == gold:
        return "judge_failure"
    return "label_or_ambiguous"


def grades_path(lang: str):
    return config.RESULTS / "retrieval_eval" / f"grades_{lang}_test.jsonl"


def grader_gold_direction(lang: str, condition: str = "pseudo_rag", path=None) -> dict:
    """Direction of the grader-gold disagreements on the test split, over the items whose
    `condition` context the graders found sufficient and on which they gave a verdict
    ("correct" or "incorrect"; "undecidable" is not a disagreement):

      gold_n_graded_incorrect  gold "no mistake" (0), graders "incorrect": the annotators
                               accepted an answer the graders reject
      gold_y_graded_correct    gold "mistake" (1), graders "correct"

    Reads only the stored grades file (no judge votes, no contexts, no API)."""
    path = path or grades_path(lang)
    c = Counter()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            g, gold = r[condition], int(r["gold_factuality"])
            c["n"] += 1
            if not g.get("sufficient"):
                continue
            c["sufficient"] += 1
            gv = {"incorrect": 1, "correct": 0}.get(g.get("verdict"))
            if gv is None or gv == gold:
                continue
            c["gold_n_graded_incorrect" if gold == 0 else "gold_y_graded_correct"] += 1
    disagree = c["gold_n_graded_incorrect"] + c["gold_y_graded_correct"]
    return {"lang": lang, "condition": condition, "n": c["n"], "sufficient": c["sufficient"],
            "disagree": disagree, "gold_n_graded_incorrect": c["gold_n_graded_incorrect"],
            "gold_y_graded_correct": c["gold_y_graded_correct"],
            "pct_gold_n_graded_incorrect": round(100 * c["gold_n_graded_incorrect"] / disagree, 1) if disagree else ""}


def write_direction(langs, out=None):
    out = out or DIRECTION_OUT
    rows = [grader_gold_direction(lang) for lang in langs]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=DIRECTION_COLUMNS)
        w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"[{r['lang']}] grader-gold disagreements on sufficient spans: {r['disagree']} "
              f"({r['gold_n_graded_incorrect']} gold 'no mistake' graded incorrect, "
              f"{r['gold_y_graded_correct']} gold 'mistake' graded correct)")
    print("wrote", out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", nargs="+", default=list(config.LANGS))
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--direction-only", action="store_true",
                    help="only write grader_gold_direction.csv (stored grades files; no votes, no contexts)")
    a = ap.parse_args()
    write_direction(a.lang)
    if a.direction_only:
        return
    rows = []
    for lang in a.lang:
        gold = data.load_labels(lang, "test")
        ex = {e["index"]: e for e in data.load_examples(lang, "test")}
        grades = {}
        gpath = config.RESULTS / "retrieval_eval" / f"grades_{lang}_test.jsonl"
        for line in open(gpath, encoding="utf-8"):
            r = json.loads(line)
            grades[r["index"]] = r
        for cond in CONDS:
            vp = judge.votes_path(lang, "factuality", "test", cond, "gpt-5-mini", "judge", "default")
            if not vp.exists():
                print(f"[error_attribution] missing votes store {vp}; skipping {lang}/{cond}")
                continue
            votes = judge.load_votes(vp)
            cons = metrics.consensus(votes)
            ctx = retrieval.load_contexts(lang, "test", cond)
            cats = Counter()
            examples = {}
            for idx, g in gold.items():
                cat = classify(g["factuality"], cons[idx], grades[idx][cond])
                cats[cat] += 1
                examples.setdefault(cat, []).append(idx)
            n = len(gold)
            rows.append({"lang": lang, "condition": cond, "n": n, **{c: cats.get(c, 0) for c in
                         ("correct", "retrieval_failure", "judge_failure", "label_or_ambiguous")},
                         **{f"pct_{c}": round(100 * cats.get(c, 0) / n, 1) for c in
                            ("correct", "retrieval_failure", "judge_failure", "label_or_ambiguous")}})
            print(f"[{lang}/{cond}] {dict(cats)}")
            for cat in ("retrieval_failure", "judge_failure", "label_or_ambiguous"):
                for idx in examples.get(cat, [])[: a.examples]:
                    e = ex[idx]
                    gr = grades[idx][cond]
                    print(f"  <{cat}> {idx} gold={gold[idx]['factuality']} vote={cons[idx]} relevance={gr['relevance']} "
                          f"sufficient={gr['sufficient']} grader_verdict={gr['verdict']} note={gr['note']!r}\n"
                          f"     Q: {e['question'][:140]}\n     A: {e['output_text'][:160]!r}\n"
                          f"     CTX: {(ctx[idx] or '')[:200]!r}")
    out = config.RESULTS / "tables" / "error_attribution.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()

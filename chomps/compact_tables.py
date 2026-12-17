"""Write the four compact result tables that the paper \\input{}s from paper/tables/.

The full (reviewer-level) tables are written by paper_tables.py into ../results/tables/;
this module writes the condensed versions used in the manuscript, in the shape of the
original submission's tables (Accuracy / Precision / Recall / Macro-F1), from the same
CSV stores so that the numbers cannot drift from the data.

    ../.venv/bin/python -m chomps.compact_tables [--paper-dir ../paper] [--mark resub]

Confidence intervals are the question-level (grouped) bootstrap intervals that
chomps.reanalysis writes to code/results/tables/ci_grouped.csv: all answers to one question
are resampled together, because validation and test hold about eight answers per question.
The retrieval table's "judged once" cost is scenario S1 of code/results/tables/pipeline_cost.csv
(one retrieval call, or one paper embedding, plus one judgment).

--mark NAME (default "resub", the manuscript's highlight macro for the Access-2026-56293
revision) wraps every CI cell, and every cell or header added in that revision, in \\NAME{...};
--mark "" writes plain cells.

Tables:
  competition_rescored.tex   stored competition predictions, official metric, test split
  factuality_main.tex        revised factuality: single judge, council, council + meta-learner
  retrieval_ablation.tex     fixed judge, one row per context condition, both languages, with cost
  fluency_main.tex           revised fluency: single judge, councils, council + meta-learner
"""
import argparse
import csv
from pathlib import Path

from . import config

APPROACH_NAME = {"approach_1": "Single judge", "approach_2": "Council", "approach_3": "Council + meta-learner"}
SPLIT_NAME = {"validation": "Validation", "test": "Test"}
LANG_NAME = {"english": "English", "spanish": "Spanish"}
DEFAULT_MARK = "resub"
# Files added by chomps.reanalysis (the cited tables live in config.RESULTS / "tables").
NEW_TABLES = config.CODE_ROOT / "results" / "tables"


def _read(name):
    p = config.RESULTS / "tables" / f"{name}.csv"
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _read_new(name):
    p = NEW_TABLES / f"{name}.csv"
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing; run ../.venv/bin/python -m chomps.reanalysis from code/")
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _f(x, nd=3):
    return "--" if x in (None, "") else f"{float(x):.{nd}f}"


def _mark(text: str, mark: str) -> str:
    """Wrap `text` in the highlight macro \\mark{...}; plain text when mark is empty."""
    return rf"\{mark}{{{text}}}" if mark else text


def grouped_ci(table: str) -> dict:
    """(lang, track, split, system) -> (macro_f1, ci_lo, ci_hi) of the question-level bootstrap
    for every cell of one manuscript table (`system` is the approach or condition name)."""
    return {(r["lang"], r["track"], r["split"], r["system"]): (r["macro_f1"], r["ci_grouped_lo"], r["ci_grouped_hi"])
            for r in _read_new("ci_grouped") if r["table"] == table}


def _ci_cell(ci: dict, key: tuple, macro_f1, mark: str) -> str:
    """The grouped CI of one cell, checked against the cell's macro-F1 so a key mix-up fails."""
    if key not in ci:
        raise KeyError(f"no grouped CI for {key} in ci_grouped.csv; run python -m chomps.reanalysis")
    f1, lo, hi = ci[key]
    if _f(f1) != _f(macro_f1):
        raise ValueError(f"ci_grouped.csv macro-F1 {f1} does not match the table's {macro_f1} for {key}")
    return _mark(f"[{_f(lo)}, {_f(hi)}]", mark)


def _metric_cells(r, ci_cell: str) -> str:
    return f"{_f(r['accuracy'])} & {_f(r['precision_y'])} & {_f(r['recall_y'])} & {_f(r['macro_f1'])} & {ci_cell}"


HEAD = (r"\textbf{Language} & \textbf{Split} & \textbf{Approach} & \textbf{Accuracy} & \textbf{Precision} & "
        r"\textbf{Recall} & \textbf{Macro-F1} & \textbf{95\% CI} \\")


def _multirow_block(lines, lang, splits, systems, rows, name_of, ci_of):
    """Append one language block: multirow language cell, one multirow per split.
    ci_of(split, system, row) gives the CI cell."""
    first_lang = True
    for split in splits:
        present = [(s, rows.get((lang, split, s))) for s in systems]
        present = [(s, r) for s, r in present if r is not None]
        for i, (s, r) in enumerate(present):
            lang_cell = rf"\multirow{{{sum(1 for sp in splits for s2 in systems if rows.get((lang, sp, s2)))}}}{{*}}{{{LANG_NAME[lang]}}}" if first_lang else ""
            first_lang = False
            split_cell = rf"\multirow{{{len(present)}}}{{*}}{{{SPLIT_NAME[split]}}}" if i == 0 else ""
            lines.append(f"{lang_cell} & {split_cell} & {name_of(s)} & {_metric_cells(r, ci_of(split, s, r))} \\\\")
        if split != splits[-1]:
            lines.append(r"\cline{2-8}")


def competition_rescored(out: Path, mark: str = DEFAULT_MARK) -> None:
    """Test split only; one block per track. Validation and train are in results/tables/."""
    rows = {(r["lang"], r["track"], r["approach"]): r for r in _read("original_rescored") if r["split"] == "test"}
    ci = grouped_ci("competition_rescored")
    lines = [r"\begin{tabular}{lllccccc}", r"\hline",
             r"\textbf{Language} & \textbf{Track} & \textbf{Approach} & \textbf{Accuracy} & \textbf{Precision} & "
             r"\textbf{Recall} & \textbf{Macro-F1} & \textbf{95\% CI} \\", r"\hline"]
    for lang in config.LANGS:
        n_lang = sum(1 for t in config.TRACKS for a in APPROACH_NAME if (lang, t, a) in rows)
        first = True
        for track in config.TRACKS:
            present = [a for a in APPROACH_NAME if (lang, track, a) in rows]
            for i, a in enumerate(present):
                lang_cell = rf"\multirow{{{n_lang}}}{{*}}{{{LANG_NAME[lang]}}}" if first else ""
                first = False
                track_cell = rf"\multirow{{{len(present)}}}{{*}}{{{track.capitalize()}}}" if i == 0 else ""
                r = rows[(lang, track, a)]
                cell = _ci_cell(ci, (lang, track, "test", a), r["macro_f1"], mark)
                lines.append(f"{lang_cell} & {track_cell} & {APPROACH_NAME[a]} & {_metric_cells(r, cell)} \\\\")
            if track != config.TRACKS[-1]:
                lines.append(r"\cline{2-8}")
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    (out / "competition_rescored.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


FACT_SYSTEMS = {"single": "Single judge", "council_ftfmt": "Council", "meta-original-none": "Council + meta-learner"}


def factuality_main(out: Path, mark: str = DEFAULT_MARK) -> None:
    rows = {(r["lang"], r["split"], r["system"]): r for r in _read("factuality_main")}
    ci = grouped_ci("factuality_main")
    lines = [r"\begin{tabular}{lllccccc}", r"\hline", HEAD, r"\hline"]
    for lang in config.LANGS:
        _multirow_block(lines, lang, ("validation", "test"), list(FACT_SYSTEMS), rows, FACT_SYSTEMS.get,
                        lambda split, s, r, lang=lang: _ci_cell(ci, (lang, "factuality", split, s), r["macro_f1"], mark))
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    (out / "factuality_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


FLU_SYSTEMS = {"single": "Single judge", "council": "Council", "council_fluft": "Fluency council",
               "meta-original-balanced-logits-fluft": "Fluency council + meta-learner"}


def fluency_main(out: Path, mark: str = DEFAULT_MARK) -> None:
    rows = {(r["lang"], r["split"], r["system"]): r for r in _read("fluency_main")}
    ci = grouped_ci("fluency_main")
    lines = [r"\begin{tabular}{lllccccc}", r"\hline", HEAD, r"\hline"]
    for lang in config.LANGS:
        _multirow_block(lines, lang, ("validation", "test"), list(FLU_SYSTEMS), rows, FLU_SYSTEMS.get,
                        lambda split, s, r, lang=lang: _ci_cell(ci, (lang, "fluency", split, s), r["macro_f1"], mark))
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    (out / "fluency_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


ABL = [("none", "No context"), ("bm25_k3", "Conventional RAG, BM25 chunks ($k=3$)"),
       ("dense_k5", "Conventional RAG, dense chunks ($k=5$)"),
       ("pseudo_rag", "Pseudo-RAG span"), ("full", "Full document")]


def _judged_once_cell(row) -> str:
    """'USD per 1k questions / median latency (s)' of scenario S1; 'n.a.' for an unrecorded latency."""
    lat = row.get("latency_median_s")
    return f"{float(row['usd']):.2f} / " + (f"{float(lat):.1f}" if lat not in (None, "") else "n.a.")


def retrieval_ablation(out: Path, mark: str = DEFAULT_MARK) -> None:
    """Test split, GPT-5 mini judge; macro-F1 with grouped CI per language; English input length,
    cost and median latency per judgment, and the total when a question is judged once (S1)."""
    rows = {(r["lang"], r["condition"]): r for r in _read("retrieval_ablation") if r["split"] == "test"}
    ci = grouped_ci("retrieval_ablation")
    cost = {}
    for r in _read("cost"):
        if r["stage"] == "judge" and r["lang"] == "english" and r["track"] == "factuality" and r["judge"] == "gpt-5-mini" and r["temp"] == "default":
            cost[r["condition"]] = r
    once = {r["condition"]: r for r in _read_new("pipeline_cost")
            if r["lang"] == "english" and r["scenario"].startswith("S1")}
    lines = [r"\begin{tabular}{lccccccc}", r"\hline",
             r"\textbf{Context given to the judge} & \multicolumn{2}{c}{\textbf{English}} & \multicolumn{2}{c}{\textbf{Spanish}} & "
             r"\multicolumn{3}{c}{" + _mark(r"\textbf{Cost (English)}", mark) + r"} \\",
             r" & \textbf{Macro-F1} & \textbf{95\% CI} & \textbf{Macro-F1} & \textbf{95\% CI} & \textbf{Input tokens} & "
             + _mark(r"\textbf{Per judgment}", mark) + " & " + _mark(r"\textbf{Judged once}", mark) + r" \\",
             r"\hline"]
    for cond, name in ABL:
        en, es, c = rows[("english", cond)], rows[("spanish", cond)], cost[cond]
        if cond not in once:
            raise KeyError(f"no S1 row for {cond} in pipeline_cost.csv; run python -m chomps.reanalysis")
        per_judgment = f"{float(c['usd_per_1000_examples_per_repeat']):.2f} / {float(c['latency_s_median']):.1f}"
        lines.append(f"{name} & {_f(en['macro_f1'])} & {_ci_cell(ci, ('english', 'factuality', 'test', cond), en['macro_f1'], mark)} & "
                     f"{_f(es['macro_f1'])} & {_ci_cell(ci, ('spanish', 'factuality', 'test', cond), es['macro_f1'], mark)} & "
                     f"{float(c['prompt_tokens_median']):,.0f} & {per_judgment} & {_mark(_judged_once_cell(once[cond]), mark)} \\\\")
    lines += [r"\hline", r"\end{tabular}"]
    (out / "retrieval_ablation.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_all(out: Path, mark: str = DEFAULT_MARK) -> None:
    out.mkdir(parents=True, exist_ok=True)
    competition_rescored(out, mark)
    factuality_main(out, mark)
    fluency_main(out, mark)
    retrieval_ablation(out, mark)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper-dir", default=str(config.ROOT / "paper"))
    ap.add_argument("--mark", default=DEFAULT_MARK,
                    help='highlight macro wrapped around CI cells and the cells added in this revision; "" for plain cells')
    a = ap.parse_args()
    if a.mark and not a.mark.isalpha():
        ap.error("--mark must be a LaTeX macro name made of letters, or empty")
    out = Path(a.paper_dir) / "tables"
    write_all(out, a.mark)
    print(f"wrote compact tables to {out}" + (f" (marked with \\{a.mark})" if a.mark else ""))


if __name__ == "__main__":
    main()

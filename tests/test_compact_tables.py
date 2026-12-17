"""Offline tests for chomps.compact_tables: the manuscript tables use the question-level
(grouped) bootstrap CIs, --mark wraps exactly the cells of this revision, and the retrieval
table keeps eight columns. Synthetic CSV stores only; no API, no ../results."""
import csv
import re

import pytest

from chomps import compact_tables as C, config

ITEM_CI = ("0.100", "0.200")      # item-level CI in the cited stores: must never be printed
GROUPED_CI = ("0.300", "0.400")   # question-level CI from ci_grouped.csv: must be printed


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _metrics(f1="0.800"):
    return {"accuracy": "0.900", "precision_y": "0.910", "recall_y": "0.920", "macro_f1": f1,
            "ci_mean_lo": ITEM_CI[0], "ci_mean_hi": ITEM_CI[1]}


@pytest.fixture
def stores(tmp_path, monkeypatch):
    """Minimal cited stores (results/tables) and reanalysis outputs (new tables) for every cell."""
    cited, new = tmp_path / "results" / "tables", tmp_path / "new"
    grouped, original, fact, flu, ret, cost, pipe = [], [], [], [], [], [], []

    def add_grouped(table, lang, track, split, system, f1="0.800"):
        grouped.append({"table": table, "lang": lang, "track": track, "split": split, "system": system,
                        "macro_f1": f1, "ci_grouped_lo": GROUPED_CI[0], "ci_grouped_hi": GROUPED_CI[1]})

    for lang in config.LANGS:
        for track in config.TRACKS:
            for a in C.APPROACH_NAME:
                original.append({"lang": lang, "track": track, "split": "test", "approach": a, **_metrics()})
                add_grouped("competition_rescored", lang, track, "test", a)
        for split in ("validation", "test"):
            for s in C.FACT_SYSTEMS:
                fact.append({"lang": lang, "split": split, "system": s, **_metrics()})
                add_grouped("factuality_main", lang, "factuality", split, s)
            for s in C.FLU_SYSTEMS:
                flu.append({"lang": lang, "split": split, "system": s, **_metrics()})
                add_grouped("fluency_main", lang, "fluency", split, s)
        for cond, _ in C.ABL:
            ret.append({"lang": lang, "split": "test", "condition": cond, **_metrics()})
            add_grouped("retrieval_ablation", lang, "factuality", "test", cond)
    for cond, _ in C.ABL:
        cost.append({"stage": "judge", "lang": "english", "track": "factuality", "condition": cond,
                     "judge": "gpt-5-mini", "temp": "default", "prompt_tokens_median": "1234.0",
                     "latency_s_median": "2.04", "usd_per_1000_examples_per_repeat": "0.4012"})
        pipe.append({"lang": "english", "condition": cond, "scenario": "S1 one judgment per question",
                     "usd": "6.1848", "latency_median_s": "" if cond == "dense_k5" else "7.457"})
        pipe.append({"lang": "english", "condition": cond, "scenario": "S2 8 answers per question share the retrieval",
                     "usd": "1.1221", "latency_median_s": ""})
    for name, rows in (("original_rescored", original), ("factuality_main", fact), ("fluency_main", flu),
                       ("retrieval_ablation", ret), ("cost", cost)):
        _write(cited / f"{name}.csv", rows)
    _write(new / "ci_grouped.csv", grouped)
    _write(new / "pipeline_cost.csv", pipe)
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(C, "NEW_TABLES", new)
    return tmp_path


def _tables(out):
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted((out).glob("*.tex"))}


def test_tables_print_the_grouped_ci_never_the_item_level_one(stores):
    out = stores / "paper" / "tables"
    C.write_all(out, mark="")
    texts = _tables(out)
    assert set(texts) == {"competition_rescored", "factuality_main", "fluency_main", "retrieval_ablation"}
    for name, text in texts.items():
        assert f"[{GROUPED_CI[0]}, {GROUPED_CI[1]}]" in text, name
        assert f"[{ITEM_CI[0]}, {ITEM_CI[1]}]" not in text, name


def test_empty_mark_writes_plain_cells(stores):
    out = stores / "plain"
    C.write_all(out, mark="")
    for name, text in _tables(out).items():
        assert "\\resub" not in text and "\\adv" not in text and "\\hl{" not in text, name


def test_mark_wraps_every_ci_cell_and_the_new_cost_cells(stores):
    out = stores / "marked"
    C.write_all(out, mark="resub")
    ci = f"[{GROUPED_CI[0]}, {GROUPED_CI[1]}]"
    for name, text in _tables(out).items():
        assert text.count(ci) > 0
        assert text.count(ci) == text.count("\\resub{" + ci + "}"), name
    ret = (out / "retrieval_ablation.tex").read_text(encoding="utf-8")
    assert "\\resub{\\textbf{Judged once}}" in ret and "\\resub{\\textbf{Per judgment}}" in ret
    assert "\\multicolumn{3}{c}{\\resub{\\textbf{Cost (English)}}}" in ret
    assert ret.count("\\resub{6.18 / ") == len(C.ABL)


def _columns(line: str) -> int:
    """Number of table columns a row spans (\\multicolumn{n} counts n)."""
    n = 0
    for cell in line.rstrip().removesuffix("\\\\").split("&"):
        m = re.search(r"\\multicolumn\{(\d+)\}", cell)
        n += int(m.group(1)) if m else 1
    return n


def test_retrieval_table_rows_have_eight_columns(stores):
    out = stores / "cols"
    C.write_all(out, mark="resub")
    rows = [ln for ln in (out / "retrieval_ablation.tex").read_text(encoding="utf-8").splitlines()
            if ln.rstrip().endswith("\\\\")]
    assert len(rows) == 2 + len(C.ABL)
    assert all(_columns(ln) == 8 for ln in rows), [(_columns(ln), ln) for ln in rows]


def test_judged_once_cell_reports_an_unrecorded_latency_as_na(stores):
    out = stores / "na"
    C.write_all(out, mark="")
    lines = (out / "retrieval_ablation.tex").read_text(encoding="utf-8").splitlines()
    dense = next(ln for ln in lines if ln.startswith("Conventional RAG, dense"))
    span = next(ln for ln in lines if ln.startswith("Pseudo-RAG span"))
    assert dense.rstrip().endswith("6.18 / n.a. \\\\")
    assert span.rstrip().endswith("0.40 / 2.0 & 6.18 / 7.5 \\\\")


def test_a_grouped_ci_for_another_cell_is_refused(stores):
    path = C.NEW_TABLES / "ci_grouped.csv"
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    rows[0]["macro_f1"] = "0.555"   # same key, different macro-F1: the CI belongs to another cell
    _write(path, rows)
    with pytest.raises(ValueError):
        C.write_all(stores / "bad", mark="")


def test_a_missing_grouped_ci_is_an_error_not_a_fallback(stores):
    path = C.NEW_TABLES / "ci_grouped.csv"
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["table"] != "factuality_main"]
    _write(path, rows)
    with pytest.raises(KeyError):
        C.factuality_main(stores / "missing", mark="")

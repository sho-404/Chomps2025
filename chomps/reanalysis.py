"""Offline re-analysis for the IEEE Access decision on Access-2026-56293 (December 2026).

Answers reviewer 1, comments 1 and 3-6, and reviewer 2, comment 5, from what is already
stored. NO API, embedding or network call is made: inputs are the votes stores
(../results/votes), the SHROOM-CAP data and competition predictions (../datasets), the
context stores (../results/contexts), the meta-learner summaries and cost.csv
(../results/tables). Outputs are NEW files under code/results/tables/; a name that
exists among the tables the manuscript cites (../results/tables) is refused.

    ../.venv/bin/python -m chomps.reanalysis                      # every analysis
    ../.venv/bin/python -m chomps.reanalysis --only structure ci  # a subset

question_id = retrieval_eval.question_ids: the index of the first example with the same
(title, question) in its split. Val/test hold 30 questions with ~8 answers each, so the
example-level bootstrap and StratifiedKFold treat correlated answers as independent.

Analyses and files
  structure     split_structure.csv  items, questions, papers, answers per question and
                                     generators per split
                split_overlap.csv    questions/papers shared between splits
                dataset_manifest.csv SHA-256 of every data, label, prediction, context and
                                     fine-tuning file (version identifiers)
  ci            ci_grouped.csv       every macro-F1 cell of the four manuscript tables:
                                     mean over repeats, the published example-level 95 % CI
                                     (recomputed and checked) and a question-level cluster
                                     bootstrap CI (2000 resamples, seed 0, percentile)
  significance  significance_grouped.csv  every comparison of significance.csv: observed
                                     difference, paired example-level CI (checked against
                                     the published one), paired cluster CI, McNemar p, and
                                     flags where the conclusion changes
  metacv        meta_cv_grouped.csv  every cv-protocol meta-learner: StratifiedKFold as
                                     published (checked) and StratifiedGroupKFold by question
                meta_coef_grouped.csv coefficient CIs of the votes-only factuality
                                     meta-learners under a question-level bootstrap
  logits        logits_by_generator.csv  token-logit distribution per generating model and
                                     where 15 falls in it
                logits_auc_grouped.csv   CV AUC of the eight logit features per generator
                                     and pooled, stratified vs grouped by question, raw vs
                                     generator-normalised features
                logits_logo.csv      leave-one-generator-out: fit on one generator's
                                     train+validation answers, test on the other's test answers
                logits_threshold.csv sensitivity of the frac_below_T feature to T
  cost          pipeline_cost.csv    end-to-end cost/latency scenarios from cost.csv
  captions      caption_runs.csv     runs behind every row of the manuscript tables

Generator normalisation (logits): token logits of generator g are z-scored with the
mean/std of g's train+validation tokens (labels unused; for leave-one-generator-out this
uses the target generator's unlabelled train+validation outputs, never its test answers);
frac_below uses g's own quantile at the pooled share of train+validation tokens below 15.
"""
import argparse
import csv
import hashlib
import itertools
import warnings
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import compact_tables, config, data, logits, meta, metrics, report
from .retrieval_eval import question_ids

OUT = config.CODE_ROOT / "results" / "tables"
CITED = config.RESULTS / "tables"
N_BOOT, SEED = 2000, 0
NEW_FILES = ("split_structure.csv", "split_overlap.csv", "dataset_manifest.csv", "ci_grouped.csv",
             "significance_grouped.csv", "meta_cv_grouped.csv", "meta_coef_grouped.csv",
             "logits_by_generator.csv", "logits_auc_grouped.csv", "logits_logo.csv", "logits_threshold.csv",
             "pipeline_cost.csv", "caption_runs.csv")
ANALYSES = ("structure", "ci", "significance", "metacv", "logits", "cost", "captions")
THRESHOLDS = (5.0, 10.0, 12.5, 15.0, 17.5, 20.0, 25.0)
POOLED = ("train", "validation")
ALL = "all"


# --- io ---------------------------------------------------------------------------------

def _fmt(key: str, v) -> str:
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return ""
        return f"{float(v):.4g}" if key.startswith("p_") else f"{float(v):.4f}"
    return str(v)


def write_csv(name: str, rows: list) -> Path:
    """Write one of NEW_FILES under code/results/tables/. Refuses any other name and any name
    that exists among the cited tables (../results/tables), so no cited file is replaced."""
    if name not in NEW_FILES:
        raise ValueError(f"{name} is not one of this module's output files")
    if (CITED / name).exists():
        raise RuntimeError(f"{CITED / name} exists: refusing to shadow a table the manuscript may cite")
    if not rows:
        raise ValueError(f"{name}: no rows")
    columns = tuple(dict.fromkeys(k for r in rows for k in r))
    meta.write_csv(OUT / name, [{k: _fmt(k, r.get(k)) for k in columns} for r in rows], columns)
    return OUT / name


def _read_cited(name: str) -> list:
    with open(CITED / name, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _close(a, b, tol=5e-5) -> bool:
    return b not in (None, "") and abs(float(a) - float(b)) <= tol


# --- data helpers -----------------------------------------------------------------------

@lru_cache(maxsize=None)
def examples(lang: str, split: str) -> tuple:
    return tuple(data.load_examples(lang, split))


@lru_cache(maxsize=None)
def qid(lang: str, split: str) -> dict:
    """index -> question_id (retrieval_eval.question_ids)."""
    return question_ids(list(examples(lang, split)))


@lru_cache(maxsize=None)
def generator(lang: str, split: str) -> dict:
    return {e["index"]: e["model_id"] for e in examples(lang, split)}


def generators(lang: str) -> list:
    return sorted({g for s in config.SPLITS for g in generator(lang, s).values()})


def _short(model_id: str) -> str:
    return model_id.split("/")[-1]


# --- 1. structure -------------------------------------------------------------------------

def _sha256(path: Path) -> tuple:
    h, n_lines, size = hashlib.sha256(), 0, 0
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
            n_lines += chunk.count(b"\n")
            size += len(chunk)
    return h.hexdigest(), n_lines, size


def structure() -> dict:
    rows, overlap = [], []
    for lang in config.LANGS:
        sets = {}
        for split in config.SPLITS:
            ex = examples(lang, split)
            per_q = Counter((e["title"], e["question"]) for e in ex)
            gens = Counter(e["model_id"] for e in ex)
            sizes = list(per_q.values())
            rows.append({"lang": lang, "split": split, "n_items": len(ex), "n_questions": len(per_q),
                         "n_papers": len({e["title"] for e in ex}), "answers_per_question_mean": len(ex) / len(per_q),
                         "answers_per_question_min": min(sizes), "answers_per_question_max": max(sizes),
                         "n_generators": len(gens), "generators": "; ".join(f"{k}={v}" for k, v in sorted(gens.items())),
                         "n_y_factuality": sum(e["labels"]["factuality"] for e in ex),
                         "n_y_fluency": sum(e["labels"]["fluency"] for e in ex)})
            sets[split] = (set(per_q), {e["title"] for e in ex}, {e["question"].strip() for e in ex})
        for a, b in itertools.combinations(config.SPLITS, 2):
            shared_papers = sorted(sets[a][1] & sets[b][1])
            overlap.append({"lang": lang, "split_a": a, "split_b": b,
                            "shared_title_question": len(sets[a][0] & sets[b][0]),
                            "shared_question_text": len(sets[a][2] & sets[b][2]),
                            "shared_papers": len(shared_papers), "shared_paper_titles": " | ".join(shared_papers)})
    manifest = []
    patterns = [config.DATASETS.glob(f"{lang}/{split}/*.jsonl") for lang in config.LANGS for split in config.SPLITS]
    patterns += [config.RESULTS.glob(f"contexts/{lang}/{split}/*.jsonl") for lang in config.LANGS for split in config.SPLITS]
    patterns += [config.CODE_ROOT.glob(f"{lang}/finetuning/*.jsonl") for lang in config.LANGS]
    patterns += [[config.CODE_ROOT / "finetuning" / "jobs.jsonl"]]
    for path in sorted({p for pat in patterns for p in pat}):
        digest, n_lines, size = _sha256(path)
        manifest.append({"path": str(path.relative_to(config.ROOT)), "bytes": size, "lines": n_lines, "sha256": digest})
    write_csv("split_structure.csv", rows)
    write_csv("split_overlap.csv", overlap)
    write_csv("dataset_manifest.csv", manifest)
    return {"structure": rows, "overlap": overlap, "manifest": manifest}


# --- 2a. confidence intervals of the manuscript tables -------------------------------------

def _ci_row(table, lang, track, split, system, gold_map, preds_by_repeat, published=None, n_boot=N_BOOT, seed=SEED):
    order = list(gold_map)
    reps = sorted(preds_by_repeat)
    lists = [metrics.align(gold_map, preds_by_repeat[r])[1] for r in reps]
    gold = [gold_map[i] for i in order]
    q = qid(lang, split)
    groups = [q[i] for i in order]
    mean = float(np.mean([metrics.scores(gold, p)["macro_f1"] for p in lists]))
    ilo, ihi = metrics.bootstrap_ci_mean(gold, lists, "macro_f1", n_boot, seed)
    glo, ghi = metrics.bootstrap_ci_mean_grouped(gold, lists, groups, "macro_f1", n_boot, seed)
    row = {"table": table, "lang": lang, "track": track, "split": split, "system": system, "n": len(gold),
           "n_questions": len(set(groups)), "n_repeats": len(reps), "macro_f1": mean,
           "ci_item_lo": ilo, "ci_item_hi": ihi, "ci_grouped_lo": glo, "ci_grouped_hi": ghi,
           "halfwidth_item": (ihi - ilo) / 2, "halfwidth_grouped": (ghi - glo) / 2,
           "width_ratio": (ghi - glo) / (ihi - ilo) if ihi > ilo else None}
    if published is not None:
        row["matches_published"] = (_close(mean, published["macro_f1"]) and _close(ilo, published["ci_mean_lo"])
                                    and _close(ihi, published["ci_mean_hi"]))
    return row


def ci_grouped(n_boot=N_BOOT, seed=SEED) -> list:
    ctx = report.Context(config.LANGS, ("validation", "test"), "pseudo_rag", n_boot, seed)
    rows = []
    pub = {(r["lang"], r["track"], r["split"], r["approach"]): r for r in _read_cited("original_rescored.csv")}
    for lang, track, split in itertools.product(config.LANGS, config.TRACKS, ("validation", "test")):
        for k in report.ORIGINAL_APPROACHES:
            if split not in report.ORIGINAL_SPLITS[k]:
                continue
            path = config.DATASETS / lang / split / f"approach_{k}_answers_{track}.jsonl"
            preds = {0: report._original_predictions(path, track)}
            rows.append(_ci_row("competition_rescored", lang, track, split, f"approach_{k}",
                                ctx.gold(lang, split, track), preds, pub.get((lang, track, split, f"approach_{k}")),
                                n_boot, seed))
    for table, track, condition, names in (("factuality_main", "factuality", "pseudo_rag", compact_tables.FACT_SYSTEMS),
                                           ("fluency_main", "fluency", "none", compact_tables.FLU_SYSTEMS)):
        pub = {(r["lang"], r["split"], r["system"]): r for r in _read_cited(f"{table}.csv")}
        for lang in config.LANGS:
            systems = {s.name: s for s in report.main_systems(lang, track, condition)}
            for split in ("validation", "test"):
                for name in names:
                    s = systems[name]
                    if split not in s.splits:
                        continue
                    rows.append(_ci_row(table, lang, track, split, name, ctx.gold(lang, split, track),
                                        ctx.predictions(lang, track, split, s), pub.get((lang, split, name)), n_boot, seed))
    pub = {(r["lang"], r["split"], r["condition"]): r for r in _read_cited("retrieval_ablation.csv")}
    for lang, split, cond in itertools.product(config.LANGS, ("validation", "test"), report.RETRIEVAL_CONDITIONS):
        s = report._one("single", report.SINGLE_JUDGE, cond)
        if ctx._store(lang, "factuality", split, s.members[0]) is None:
            continue
        rows.append(_ci_row("retrieval_ablation", lang, "factuality", split, cond, ctx.gold(lang, split, "factuality"),
                            ctx.predictions(lang, "factuality", split, s), pub.get((lang, split, cond)), n_boot, seed))
    write_csv("ci_grouped.csv", rows)
    return rows


# --- 2b. paired comparisons -------------------------------------------------------------

def _excl0(lo, hi) -> bool:
    return lo > 0 or hi < 0


def significance_grouped(n_boot=N_BOOT, seed=SEED) -> list:
    ctx = report.Context(config.LANGS, config.SPLITS, "pseudo_rag", n_boot, seed)
    pub = {(r["lang"], r["track"], r["split"], r["family"], r["system_a"], r["system_b"], r["pred"]): r
           for r in _read_cited("significance.csv")}
    rows = []
    for lang, track, split in itertools.product(config.LANGS, config.TRACKS, config.SPLITS):
        order = list(ctx.gold(lang, split, track))
        q = qid(lang, split)
        groups = [q[i] for i in order]
        for family, a, b in report.comparisons(lang, track, ctx.condition_for(track)):
            if split not in a.splits or split not in b.splits or not ctx.need(
                    lang, track, split, a, b, group=f"{track} {family}: {a.name} vs {b.name}"):
                continue
            for which in report.PREDS:
                gold, xa = ctx.view(lang, track, split, a, which)
                _, xb = ctx.view(lang, track, split, b, which)
                fa, fb = metrics.scores(gold, xa)["macro_f1"], metrics.scores(gold, xb)["macro_f1"]
                _, ilo, ihi = metrics.paired_bootstrap_diff(gold, xa, xb, "macro_f1", n_boot, seed)
                gmean, glo, ghi = metrics.paired_bootstrap_diff_grouped(gold, xa, xb, groups, "macro_f1", n_boot, seed)
                nb, nc, p = metrics.mcnemar(gold, xa, xb)
                key = (lang, track, split, family, a.name, b.name, which)
                pr = pub.get(key)
                ie, ge = _excl0(ilo, ihi), _excl0(glo, ghi)
                rows.append({"lang": lang, "track": track, "split": split, "family": family, "system_a": a.name,
                             "system_b": b.name, "pred": which, "n": len(gold), "n_questions": len(set(groups)),
                             "macro_f1_a": fa, "macro_f1_b": fb, "diff": fa - fb,
                             "ci_item_lo": ilo, "ci_item_hi": ihi, "ci_grouped_lo": glo, "ci_grouped_hi": ghi,
                             "grouped_boot_mean": gmean, "mcnemar_b": nb, "mcnemar_c": nc, "p_mcnemar": p,
                             "excludes0_item": ie, "excludes0_grouped": ge, "conclusion_changes": ie != ge,
                             "mcnemar_sig": p < 0.05, "mcnemar_vs_grouped_disagree": (p < 0.05) != ge,
                             "matches_published": None if pr is None else (_close(ilo, pr["ci_lo"]) and _close(ihi, pr["ci_hi"])
                                                                          and _close(fa - fb, pr["diff"]))})
    write_csv("significance_grouped.csv", rows)
    return rows


# --- 3. meta-learner CV grouped by question ---------------------------------------------------

def _meta_inputs(lang, track, condition, judges, fmt, temp, use_logits, repeat=0) -> dict:
    out = {}
    for s in config.SPLITS:
        ex = list(examples(lang, s))
        votes = {j: meta.load_vote_map(lang, track, s, condition, j, fmt, temp, repeat) for j in judges}
        V = meta.vote_matrix(ex, votes, judges, f"{lang}/{track}/{s}/{condition}")
        L = logits.feature_matrix(ex)
        out[s] = {"V": V, "L": L, "X": np.hstack([V, L]) if use_logits else V, "y": meta.labels(ex, track),
                  "q": np.array([qid(lang, s)[e["index"]] for e in ex]),
                  "g": np.array([e["model_id"] for e in ex])}
    return out


def _cv_scores(make, X, y, folds) -> tuple:
    """(fold macro-F1s, pooled out-of-fold macro-F1, fold test-class counts)."""
    oof = np.empty(y.size, dtype=int)
    scores, classes = [], []
    for tr, te in folds:
        model = meta.fit(make(), X[tr], y[tr])
        pred = model.predict(X[te])
        oof[te] = pred
        scores.append(meta.macro_f1(y[te], pred))
        classes.append(f"{int((y[te] == 0).sum())}/{int((y[te] == 1).sum())}")
    return scores, meta.macro_f1(y, oof), classes


def _summary_files() -> list:
    """(path, rows, tag) of every cv-protocol meta-learner summary in ../results/tables."""
    out = []
    for path in sorted(CITED.glob("meta_*_cv_*.csv")):
        with open(path, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        r0 = rows[0]
        prefix = f"meta_{r0['lang']}_{r0['track']}_{r0['condition']}_{r0['protocol']}_{r0['class_weight']}"
        if not path.stem.startswith(prefix):
            raise ValueError(f"{path}: name does not match its rows ({prefix})")
        tag = path.stem[len(prefix):].replace("_logits", "").lstrip("_")
        out.append((path, rows, tag))
    return out


def meta_cv_grouped() -> list:
    rows = []
    for path, srows, tag in _summary_files():
        r0 = srows[0]
        lang, track, condition, cw = r0["lang"], r0["track"], r0["condition"], r0["class_weight"]
        judges, fmt, temp = r0["judges"].split(";"), r0["fmt"], r0["temp"]
        use_logits = r0["features"] == "votes+logits"
        d = _meta_inputs(lang, track, condition, judges, fmt, temp, use_logits)
        X = np.vstack([d["train"]["X"], d["validation"]["X"]])
        y = np.concatenate([d["train"]["y"], d["validation"]["y"]])
        groups = np.concatenate([d["train"]["q"], d["validation"]["q"]])

        def make():
            return meta.make_model(cw, len(judges), len(logits.FEATURES) if use_logits else 0)

        s_scores, s_oof, _ = _cv_scores(make, X, y, meta.cv_folds(y))
        g_scores, g_oof, g_classes = _cv_scores(make, X, y, meta.group_cv_folds(y, groups))
        test_pred = meta.fit(make(), X, y).predict(d["test"]["X"])
        pub = {(x["kind"], x["term"]): x["estimate"] for x in srows if x["repeat"] == "0"}
        variant = meta.system_name("cv", cw, use_logits, tag)
        rows.append({"lang": lang, "track": track, "condition": condition, "variant": variant,
                     "judges": " + ".join(judges), "fmt": fmt, "temp": temp, "n_fit": int(y.size),
                     "n_fit_pos": int(y.sum()), "n_questions_fit": len(set(groups.tolist())),
                     "cv_stratified_mean": float(np.mean(s_scores)), "cv_stratified_std": float(np.std(s_scores, ddof=1)),
                     "cv_stratified_oof": s_oof,
                     "cv_grouped_mean": float(np.mean(g_scores)), "cv_grouped_std": float(np.std(g_scores, ddof=1)),
                     "cv_grouped_oof": g_oof, "cv_grouped_folds": " ".join(f"{v:.4f}" for v in g_scores),
                     "cv_grouped_fold_classes_n/y": " ".join(g_classes),
                     "test_macro_f1": meta.macro_f1(d["test"]["y"], test_pred),
                     "matches_published": (_close(np.mean(s_scores), pub.get(("cv_macro_f1", "mean")))
                                           and _close(np.std(s_scores, ddof=1), pub.get(("cv_macro_f1", "std")))
                                           and _close(meta.macro_f1(d["test"]["y"], test_pred), pub.get(("macro_f1", "test"))))})
    write_csv("meta_cv_grouped.csv", rows)
    return rows


def _grouped_coef_ci(make, X, y, groups, n_boot=N_BOOT, seed=SEED) -> tuple:
    """Percentile 95 % CI of the coefficients over refits on question-level resamples.
    Resamples with one class only, or whose fit does not converge, are skipped and counted."""
    codes, n_groups = metrics.group_codes(groups)
    members = [np.flatnonzero(codes == c) for c in range(n_groups)]
    rng = np.random.default_rng(seed)
    draws, skipped = [], 0
    for _ in range(n_boot):
        idx = np.concatenate([members[c] for c in rng.integers(0, n_groups, size=n_groups)])
        if np.unique(y[idx]).size < 2:
            skipped += 1
            continue
        try:
            draws.append(meta.coefficients(meta.fit(make(), X[idx], y[idx])))
        except ConvergenceWarning:
            skipped += 1
    lo, hi = np.percentile(np.array(draws), [2.5, 97.5], axis=0)
    return lo, hi, skipped


def meta_coef_grouped() -> list:
    """Votes-only factuality meta-learners on the competition spans (the coefficient quoted in
    the manuscript): published stratified example-level CI vs question-level bootstrap CI."""
    rows = []
    for lang in config.LANGS:
        for protocol, cw in (("original", "none"), ("cv", "none"), ("original", "balanced"), ("cv", "balanced")):
            path = meta.summary_path(lang, "factuality", "pseudo_rag", protocol, cw, False)
            with open(path, encoding="utf-8") as fh:
                srows = [r for r in csv.DictReader(fh) if r["repeat"] == "0" and r["kind"] == "coef"]
            judges, fmt, temp = srows[0]["judges"].split(";"), srows[0]["fmt"], srows[0]["temp"]
            d = _meta_inputs(lang, "factuality", "pseudo_rag", judges, fmt, temp, False)
            fit_splits = ("train",) if protocol == "original" else POOLED
            X = np.vstack([d[s]["X"] for s in fit_splits])
            y = np.concatenate([d[s]["y"] for s in fit_splits])
            groups = np.concatenate([d[s]["q"] for s in fit_splits])

            def make():
                return meta.make_model(cw, len(judges))

            beta = meta.coefficients(meta.fit(make(), X, y))
            lo, hi, skipped = _grouped_coef_ci(make, X, y, groups)
            for k, term in enumerate(["intercept", *judges]):
                pub = next(r for r in srows if r["term"] == term)
                rows.append({"lang": lang, "variant": meta.system_name(protocol, cw, False), "fit_on": "+".join(fit_splits),
                             "term": term, "estimate": float(beta[k]), "published_estimate": float(pub["estimate"]),
                             "ci_published_lo": float(pub["ci_lo"]), "ci_published_hi": float(pub["ci_hi"]),
                             "ci_grouped_lo": float(lo[k]), "ci_grouped_hi": float(hi[k]),
                             "n_fit": int(y.size), "n_questions_fit": len(set(groups.tolist())), "resamples_skipped": skipped})
    write_csv("meta_coef_grouped.csv", rows)
    return rows


# --- 4. token logits per generator ------------------------------------------------------------

def _tokens(lang, splits, gen=None) -> np.ndarray:
    xs = [logits.token_logits(e) for s in splits for e in examples(lang, s) if gen in (None, e["model_id"])]
    return np.concatenate(xs)


@lru_cache(maxsize=None)
def norm_stats(lang: str) -> dict:
    """{generator: (mean, std, threshold)} from train+validation tokens; threshold = the
    generator's quantile at the pooled share of train+validation tokens below 15."""
    q_star = float(np.mean(_tokens(lang, POOLED) < logits.LOW_LOGIT))
    out = {}
    for g in generators(lang):
        x = _tokens(lang, POOLED, g)
        out[g] = (float(x.mean()), float(x.std()), float(np.quantile(x, q_star)))
    return out


def norm_features(example: dict, stats: tuple) -> list:
    """The eight features on generator-normalised logits (see the module docstring)."""
    mu, sd, thr = stats
    x = logits.token_logits(example)
    z = (x - mu) / sd
    p10, p25 = np.percentile(z, [10, 25])
    return [float(v) for v in (z.mean(), z.std(), z.min(), p10, p25, np.mean(x < thr), x.size, z[:logits.FIRST_K].mean())]


def feature_variant(ex: dict, lang: str, variant: str) -> list:
    """raw (logits.features), norm (generator-normalised), T=<t> (frac_below_t instead of
    frac_below_15), no_frac (the seven other features), gen (only a generator indicator: the
    baseline that knows which model wrote the answer) or raw+gen (raw plus that indicator)."""
    if variant == "raw":
        return logits.features(ex)
    if variant in ("gen", "raw+gen"):
        ind = [1.0 if ex["model_id"] == generators(lang)[0] else 0.0]
        return ind if variant == "gen" else logits.features(ex) + ind
    if variant == "norm":
        return norm_features(ex, norm_stats(lang)[ex["model_id"]])
    f = logits.features(ex)
    k = logits.FEATURES.index("frac_below_15")
    if variant == "no_frac":
        return f[:k] + f[k + 1:]
    if variant.startswith("T="):
        f[k] = float(np.mean(logits.token_logits(ex) < float(variant[2:])))
        return f
    raise ValueError(f"unknown feature variant {variant!r}")


def _matrix(exs, lang, variant) -> np.ndarray:
    return np.array([feature_variant(e, lang, variant) for e in exs], dtype=float)


def logits_by_generator() -> list:
    rows = []
    for lang in config.LANGS:
        for scope, splits in (("train+validation", POOLED), ("all splits", config.SPLITS)):
            for g in [None, *generators(lang)]:
                x = _tokens(lang, splits, g)
                exs = [e for s in splits for e in examples(lang, s) if g in (None, e["model_id"])]
                frac = np.array([np.mean(logits.token_logits(e) < logits.LOW_LOGIT) for e in exs])
                p25, med, p75 = np.percentile(x, [25, 50, 75])
                rows.append({"lang": lang, "scope": scope, "generator": g or ALL, "n_answers": len(exs),
                             "n_tokens": int(x.size), "mean": float(x.mean()), "std": float(x.std()), "p25": p25,
                             "median": med, "p75": p75, "iqr": p75 - p25, "share_tokens_below_15": float(np.mean(x < 15)),
                             "percentile_of_15": 100 * float(np.mean(x < 15)),
                             "answer_frac_below_15_mean": float(frac.mean()),
                             "answer_frac_below_15_median": float(np.median(frac)),
                             "norm_threshold": norm_stats(lang)[g][2] if g else None})
    write_csv("logits_by_generator.csv", rows)
    return rows


def _auc_cv(X, y, folds) -> tuple:
    """(fold AUCs where defined, pooled out-of-fold AUC)."""
    oof = np.empty(y.size)
    aucs = []
    for tr, te in folds:
        model = meta.fit(make_pipeline(StandardScaler(), meta.logreg(None)), X[tr], y[tr])
        oof[te] = model.predict_proba(X[te])[:, 1]
        if np.unique(y[te]).size == 2:
            aucs.append(float(roc_auc_score(y[te], oof[te])))
    return aucs, float(roc_auc_score(y, oof))


def _subset(lang, splits, gen):
    return [e for s in splits for e in examples(lang, s) if gen in (None, ALL, e["model_id"])]


def logits_auc_grouped() -> list:
    rows = []
    for lang, track in itertools.product(config.LANGS, config.TRACKS):
        for gen in [ALL, *generators(lang)]:
            exs = _subset(lang, POOLED, gen)
            y = meta.labels(exs, track)
            groups = _question_groups(lang, exs)
            for variant in ("raw", "norm", *(("gen", "raw+gen") if gen == ALL else ())):
                X = _matrix(exs, lang, variant)
                for cv_kind in ("stratified", "grouped"):
                    try:
                        folds = meta.cv_folds(y) if cv_kind == "stratified" else meta.group_cv_folds(y, groups)
                    except ValueError as e:
                        rows.append({"lang": lang, "track": track, "generator": gen, "features": variant, "cv": cv_kind,
                                     "n": int(y.size), "n_pos": int(y.sum()), "note": str(e)})
                        continue
                    aucs, oof = _auc_cv(X, y, folds)
                    rows.append({"lang": lang, "track": track, "generator": gen, "features": variant, "cv": cv_kind,
                                 "n": int(y.size), "n_pos": int(y.sum()), "n_questions": len(set(groups.tolist())),
                                 "auc_fold_mean": float(np.mean(aucs)), "auc_fold_std": float(np.std(aucs, ddof=1)),
                                 "folds_with_both_classes": len(aucs), "auc_oof": oof, "note": ""})
    write_csv("logits_auc_grouped.csv", rows)
    return rows


@lru_cache(maxsize=None)
def _split_index(lang: str) -> dict:
    """index -> split (indices carry a split prefix such as en-val-, not the split name)."""
    return {e["index"]: s for s in config.SPLITS for e in examples(lang, s)}


def _question_groups(lang, exs) -> np.ndarray:
    split_of = _split_index(lang)
    return np.array([qid(lang, split_of[e["index"]])[e["index"]] for e in exs])


LOGO_COUNCIL = {"factuality": ("pseudo_rag", "factuality"), "fluency": ("none", "fluency")}


def logits_logo() -> list:
    """Fit on one generator's train+validation answers (or on all), test on one generator's
    test answers: logits-only (AUC), votes-only and votes+logits meta-learners (macro-F1, AUC)
    with the councils of the manuscript's logit meta-learners (class_weight none)."""
    rows = []
    for lang, track in itertools.product(config.LANGS, config.TRACKS):
        condition, ft_track = LOGO_COUNCIL[track]
        judges = ["gpt-5-mini", *(config.FT_DEPLOYMENTS[(ft_track, lang, b)] for b in report.FT_BASES)]
        d = _meta_inputs(lang, track, condition, judges, "judge", "default", False)
        feats = {v: {s: _matrix(examples(lang, s), lang, v) for s in config.SPLITS} for v in ("raw", "norm")}
        fit_V = np.vstack([d[s]["V"] for s in POOLED])
        fit_y = np.concatenate([d[s]["y"] for s in POOLED])
        fit_g = np.concatenate([d[s]["g"] for s in POOLED])
        te_V, te_y, te_g = d["test"]["V"], d["test"]["y"], d["test"]["g"]
        for train_gen in [ALL, *generators(lang)]:
            tr = np.ones(fit_y.size, bool) if train_gen == ALL else fit_g == train_gen
            for test_gen in generators(lang):
                te = te_g == test_gen
                for variant in ("raw", "norm"):
                    fit_L = np.vstack([feats[variant][s] for s in POOLED])
                    te_L = feats[variant]["test"]
                    models = {"logits_only": (make_pipeline(StandardScaler(), meta.logreg(None)), fit_L, te_L),
                              "votes_logits": (meta.make_model("none", len(judges), len(logits.FEATURES)),
                                               np.hstack([fit_V, fit_L]), np.hstack([te_V, te_L]))}
                    if variant == "raw":
                        models["votes_only"] = (meta.make_model("none", len(judges)), fit_V, te_V)
                    for name, (model, Xf, Xt) in models.items():
                        m = meta.fit(model, Xf[tr], fit_y[tr])
                        proba = m.predict_proba(Xt[te])[:, list(m.classes_).index(1)]
                        rows.append({"lang": lang, "track": track, "train_generator": _short(train_gen),
                                     "test_generator": _short(test_gen),
                                     "transfer": "pooled" if train_gen == ALL else ("same" if train_gen == test_gen else "unseen"),
                                     "features": "votes" if name == "votes_only" else variant, "model": name,
                                     "n_train": int(tr.sum()), "n_train_pos": int(fit_y[tr].sum()),
                                     "n_test": int(te.sum()), "n_test_pos": int(te_y[te].sum()),
                                     "auc": float(roc_auc_score(te_y[te], proba)),
                                     "macro_f1": meta.macro_f1(te_y[te], m.predict(Xt[te]))})
    write_csv("logits_logo.csv", rows)
    return rows


def logits_threshold() -> list:
    rows = []
    for lang, track in itertools.product(config.LANGS, config.TRACKS):
        exs = _subset(lang, POOLED, ALL)
        y = meta.labels(exs, track)
        groups = _question_groups(lang, exs)
        folds = meta.group_cv_folds(y, groups)
        for variant in [*(f"T={t:g}" for t in THRESHOLDS), "no_frac", "norm"]:
            X = _matrix(exs, lang, variant)
            aucs, oof = _auc_cv(X, y, folds)
            uni = None
            if variant.startswith("T="):
                k = logits.FEATURES.index("frac_below_15")
                uni = float(roc_auc_score(y, X[:, k]))
            rows.append({"lang": lang, "track": track, "features": variant, "n": int(y.size), "n_pos": int(y.sum()),
                         "auc_grouped_fold_mean": float(np.mean(aucs)), "auc_grouped_fold_std": float(np.std(aucs, ddof=1)),
                         "auc_grouped_oof": oof, "auc_frac_feature_alone": uni})
    write_csv("logits_threshold.csv", rows)
    return rows


# --- 5. end-to-end cost and latency --------------------------------------------------------------

COST_CONDITIONS = ("pseudo_rag", "full", "dense_k5", "bm25_k3", "none")
COUNCIL_FT_FMT = "ft"  # the council of Table 7 queries its fine-tuned members in their fine-tuning format


def _usd(r) -> float:
    return float(r["usd_per_1000_examples_per_repeat"]) / 1000


def pipeline_cost_rows(cost_rows: list, lang: str, answers_per_question: float) -> list:
    """Scenario rows for one language from cost.csv rows (pure; see pipeline_cost)."""
    judge = {(r["condition"], r["judge"], r["fmt"]): r for r in cost_rows
             if r["stage"] == "judge" and r["lang"] == lang and r["track"] == "factuality" and r["temp"] == "default"}
    retr = {r["condition"]: r for r in cost_rows if r["stage"] == "retrieval" and r["lang"] == lang}
    price = config.PRICES_USD_PER_M
    # Fine-tuned members were run on the pseudo-RAG spans only; on other contexts their cost is
    # estimated from GPT-5 mini's prompt tokens on that context minus the measured prompt-format
    # difference on the spans (same o200k tokenizer), at list prices, one completion token.
    gpt_span = float(judge[("pseudo_rag", "gpt-5-mini", "judge")]["prompt_tokens_mean"])
    out = []
    for cond in COST_CONDITIONS:
        j = judge[("pseudo_rag" if cond == "pseudo_rag" else cond, "gpt-5-mini", "judge")]
        judge_usd, judge_lat_med, judge_lat_mean = _usd(j), float(j["latency_s_median"]), float(j["latency_s_mean"])
        if cond == "pseudo_rag":
            r = retr["pseudo_rag_rerun"]
            retr_usd, retr_lat_med, retr_lat_mean, retr_note = _usd(r), float(r["latency_s_median"]), float(r["latency_s_mean"]), "GPT-5 mini extraction (re-extraction run)"
        elif cond.startswith("dense"):
            r = retr[cond]
            retr_usd, retr_lat_med, retr_lat_mean, retr_note = _usd(r), None, None, "embedding of the whole paper + query (latency not recorded)"
        else:
            retr_usd, retr_lat_med, retr_lat_mean, retr_note = 0.0, 0.0, 0.0, "no paid retrieval (BM25 runs locally)" if cond.startswith("bm25") else "no retrieval"
        ft_usd, ft_note = 0.0, "measured"
        for base in report.FT_BASES:
            dep = config.FT_DEPLOYMENTS[("factuality", lang, base)]
            key = (cond, dep, COUNCIL_FT_FMT)
            if cond == "none":
                ft_usd, ft_note = None, "no council: the fine-tuning format has no context-free variant"
                break
            if key in judge:
                ft_usd += _usd(judge[key])
                continue
            span = judge[("pseudo_rag", dep, COUNCIL_FT_FMT)]
            p_in = float(j["prompt_tokens_mean"]) - (gpt_span - float(span["prompt_tokens_mean"]))
            pk = price[config.price_key(dep)]
            ft_usd += (p_in * pk["input"] + float(span["completion_tokens_mean"]) * pk["output"]) / 1e6
            ft_note = "fine-tuned members estimated from tokens"

        if retr_lat_med is None:
            med = mean = None
        else:
            med, mean = retr_lat_med + judge_lat_med, retr_lat_mean + judge_lat_mean
        base = {"lang": lang, "condition": cond, "retrieval_usd_per_1000": 1000 * retr_usd,
                "judge_usd_per_1000": 1000 * judge_usd, "retrieval_latency_median_s": retr_lat_med,
                "retrieval_latency_mean_s": retr_lat_mean, "judge_latency_median_s": judge_lat_med,
                "retrieval_note": retr_note}
        out.append({**base, "scenario": "S1 one judgment per question", "unit": "USD per 1000 questions",
                    "usd": 1000 * (retr_usd + judge_usd), "latency_median_s": med, "latency_mean_s": mean,
                    "note": "latency = retrieval + one judgment, sequential"})
        for k, label in ((8.0, "S2 8 answers per question share the retrieval"),
                         (answers_per_question, f"S2b {answers_per_question:.1f} answers per question (pooled splits)")):
            out.append({**base, "scenario": label, "unit": "USD per 1000 judgments",
                        "usd": 1000 * (retr_usd / k + judge_usd), "latency_median_s": None, "latency_mean_s": None,
                        "note": "retrieval amortised over the answers of one question"})
        out.append({**base, "scenario": "S3 3-judge council (GPT-5 mini + fine-tuned GPT-4.1 mini and nano)",
                    "unit": "USD per 1000 questions",
                    "usd": None if ft_usd is None else 1000 * (retr_usd + judge_usd + ft_usd),
                    "latency_median_s": med, "latency_mean_s": mean,
                    "note": f"{ft_note}; members in parallel; fine-tuned hosting ($1.70/h per deployment) excluded"})
        out.append({**base, "scenario": "S4 5 repeated runs", "unit": "USD per 1000 questions",
                    "usd": 1000 * (retr_usd + 5 * judge_usd), "latency_median_s": med, "latency_mean_s": mean,
                    "note": "runs in parallel"})
    span = next(r for r in out if r["condition"] == "pseudo_rag")
    full = next(r for r in out if r["condition"] == "full")
    n_star = span["retrieval_usd_per_1000"] / (full["judge_usd_per_1000"] - span["judge_usd_per_1000"])
    for r in out:
        r["breakeven_judgments_vs_full"] = n_star if r["condition"] == "pseudo_rag" else None
        r["prices"] = "Azure list prices Oct 2026, no prompt-caching discount (full-document cost is an upper bound)"
    return out


def pipeline_cost() -> list:
    cost_rows = _read_cited("cost.csv")
    rows = []
    for lang in config.LANGS:
        n_items = sum(len(examples(lang, s)) for s in config.SPLITS)
        n_q = sum(len(set(qid(lang, s).values())) for s in config.SPLITS)
        rows += pipeline_cost_rows(cost_rows, lang, n_items / n_q)
    write_csv("pipeline_cost.csv", rows)
    return rows


# --- 6. runs behind the manuscript tables -------------------------------------------------------

def caption_runs() -> list:
    from . import judge
    rows = []
    sel = {"factuality_main": ("system", set(compact_tables.FACT_SYSTEMS), ("validation", "test")),
           "fluency_main": ("system", set(compact_tables.FLU_SYSTEMS), ("validation", "test")),
           "retrieval_ablation": ("condition", {c for c, _ in compact_tables.ABL}, ("test",)),
           "original_rescored": ("approach", {"approach_1", "approach_2", "approach_3"}, ("test",))}
    for table, (col, keep, splits) in sel.items():
        for r in _read_cited(f"{table}.csv"):
            if r[col] in keep and r["split"] in splits:
                rows.append({"table": table, "lang": r["lang"], "track": r.get("track", ""), "split": r["split"],
                             "row": r[col], "n_repeats": r["n_repeats"], "members": r.get("members", "")})
    for lang, track in itertools.product(config.LANGS, config.TRACKS):
        condition = "pseudo_rag" if track == "factuality" else "none"
        for dep in [config.FT_DEPLOYMENTS[(track, lang, b)] for b in report.FT_BASES] + \
                   ([config.FT_DEPLOYMENTS[("factuality", lang, b)] for b in report.FT_BASES] if track == "fluency" else []):
            for fmt, temp in itertools.product(("judge", "ft"), ("default", "0", "1.0")):
                path = judge.votes_path(lang, track, "test", condition, dep, fmt, temp)
                if path.exists():
                    rows.append({"table": "store", "lang": lang, "track": track, "split": "test",
                                 "row": f"{dep}[{condition},{fmt},t{temp}]",
                                 "n_repeats": len(judge.load_votes(path)), "members": str(path.relative_to(config.ROOT))})
    write_csv("caption_runs.csv", rows)
    return rows


# --- main ------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m chomps.reanalysis", description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="+", choices=ANALYSES, default=list(ANALYSES))
    a = ap.parse_args(argv)
    warnings.simplefilter("ignore", FutureWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = {"structure": structure, "ci": ci_grouped, "significance": significance_grouped,
            "metacv": lambda: (meta_cv_grouped(), meta_coef_grouped()),
            "logits": lambda: (logits_by_generator(), logits_auc_grouped(), logits_logo(), logits_threshold()),
            "cost": pipeline_cost, "captions": caption_runs}
    for name in a.only:
        jobs[name]()
        print(f"[reanalysis] {name}: done", flush=True)


if __name__ == "__main__":
    main()

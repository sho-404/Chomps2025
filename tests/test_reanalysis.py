"""Offline tests for the Access-2026-56293 re-analysis: grouped (cluster) bootstrap in
chomps.metrics, grouped CV folds in chomps.meta, and the pure parts of chomps.reanalysis.
Synthetic data only; no API, no ../datasets."""
import numpy as np
import pytest

from chomps import config, logits, meta, metrics as M, reanalysis as R


def _case(seed: int, n: int = 120, p_pos: float = 0.75, flip: float = 0.2) -> tuple:
    rng = np.random.default_rng(seed)
    gold = (rng.random(n) < p_pos).astype(int).tolist()
    pred = ["y" if (g == 1) != (rng.random() < flip) else "n" for g in gold]
    pred_b = ["y" if (g == 1) != (rng.random() < 0.3) else "n" for g in gold]
    return gold, pred, pred_b


@pytest.mark.parametrize("seed", range(4))
def test_singleton_groups_reproduce_the_example_bootstrap(seed):
    gold, a, b = _case(seed)
    groups = list(range(len(gold)))
    assert M.bootstrap_ci_grouped(gold, a, groups, n_boot=500, seed=seed) == M.bootstrap_ci(gold, a, n_boot=500, seed=seed)
    assert M.bootstrap_ci_mean_grouped(gold, [a, b], groups, n_boot=500, seed=seed) == \
        M.bootstrap_ci_mean(gold, [a, b], n_boot=500, seed=seed)
    assert M.paired_bootstrap_diff_grouped(gold, a, b, groups, n_boot=500, seed=seed) == \
        pytest.approx(M.paired_bootstrap_diff(gold, a, b, n_boot=500, seed=seed), abs=1e-12)


@pytest.mark.parametrize("k", (2, 8))
def test_duplicated_answers_in_one_group_equal_the_deduplicated_example_bootstrap(k):
    gold, a, b = _case(7, n=60)
    dup = lambda xs: [x for x in xs for _ in range(k)]  # noqa: E731
    groups = [i for i in range(len(gold)) for _ in range(k)]
    assert M.bootstrap_ci_grouped(dup(gold), dup(a), groups, n_boot=400, seed=3) == \
        pytest.approx(M.bootstrap_ci(gold, a, n_boot=400, seed=3), abs=1e-12)
    assert M.paired_bootstrap_diff_grouped(dup(gold), dup(a), dup(b), groups, n_boot=400, seed=3) == \
        pytest.approx(M.paired_bootstrap_diff(gold, a, b, n_boot=400, seed=3), abs=1e-12)


def test_cluster_bootstrap_is_wider_when_answers_within_a_question_agree():
    rng = np.random.default_rng(0)
    gold, pred, groups = [], [], []
    for q in range(30):  # 30 questions x 8 answers; the judge is right or wrong per question
        right = rng.random() < 0.8
        for _ in range(8):
            g = int(rng.random() < 0.7)
            gold.append(g)
            pred.append(("y" if g else "n") if right else ("n" if g else "y"))
            groups.append(q)
    item = M.bootstrap_ci(gold, pred, n_boot=1000, seed=0)
    grouped = M.bootstrap_ci_grouped(gold, pred, groups, n_boot=1000, seed=0)
    assert grouped[1] - grouped[0] > 1.5 * (item[1] - item[0])


def test_group_weights_rows_draw_every_group_count_once_per_draw():
    groups = ["q1"] * 3 + ["q2"] * 5 + ["q3"]
    w = M.group_weights(groups, n_boot=50, seed=1)
    codes, n_groups = M.group_codes(groups)
    assert w.shape == (50, 9) and n_groups == 3
    for row in w:
        per_group = [row[np.flatnonzero(codes == c)[0]] for c in range(n_groups)]
        assert sum(per_group) == n_groups
        for c in range(n_groups):
            assert len(set(row[codes == c])) == 1


def test_grouped_inputs_are_validated():
    gold, a, _ = _case(1, n=10)
    with pytest.raises(ValueError):
        M.bootstrap_ci_grouped(gold, a, list(range(9)))
    with pytest.raises(ValueError):
        M.group_weights([1, 2], n_boot=0, seed=0)


def test_group_cv_folds_keep_each_question_in_one_fold():
    rng = np.random.default_rng(2)
    groups = np.repeat([f"q{i}" for i in range(40)], 6)
    y = (rng.random(groups.size) < 0.3).astype(int)
    folds = meta.group_cv_folds(y, groups)
    assert len(folds) == meta.N_SPLITS
    seen = np.concatenate([te for _, te in folds])
    assert sorted(seen.tolist()) == list(range(y.size))
    for tr, te in folds:
        assert not set(groups[tr]) & set(groups[te])
    with pytest.raises(ValueError):
        meta.group_cv_folds(y[:12], groups[:12])  # 2 groups < 5 folds


def _cost_row(stage, lang, condition, judge, fmt, usd, p_mean=0.0, c_mean=1.0, lat_med="", lat_mean=""):
    return {"stage": stage, "lang": lang, "track": "factuality", "condition": condition, "judge": judge, "fmt": fmt,
            "temp": "default" if stage == "judge" else "", "usd_per_1000_examples_per_repeat": str(usd),
            "prompt_tokens_mean": str(p_mean), "completion_tokens_mean": str(c_mean),
            "latency_s_median": str(lat_med), "latency_s_mean": str(lat_mean)}


def test_pipeline_cost_scenarios_add_retrieval_once():
    rows = [_cost_row("retrieval", "english", "pseudo_rag_rerun", "gpt-5-mini", "", 6.0, lat_med=5, lat_mean=10),
            _cost_row("retrieval", "english", "dense_k5", "text-embedding-3-large", "", 4.0)]
    for cond, usd, p in (("pseudo_rag", 0.4, 400), ("full", 5.0, 18000), ("dense_k5", 0.6, 1100),
                         ("bm25_k3", 0.5, 800), ("none", 0.8, 400)):
        rows.append(_cost_row("judge", "english", cond, "gpt-5-mini", "judge", usd, p_mean=p, lat_med=2, lat_mean=3))
    for dep, usd in (("ft-fact-en-mini", 0.24), ("ft-fact-en-nano", 0.06)):
        rows.append(_cost_row("judge", "english", "pseudo_rag", dep, "ft", usd, p_mean=230))
    out = R.pipeline_cost_rows(rows, "english", 6.0)
    get = lambda cond, sc: next(r for r in out if r["condition"] == cond and r["scenario"].startswith(sc))  # noqa: E731
    assert get("pseudo_rag", "S1")["usd"] == pytest.approx(6.4)
    assert get("full", "S1")["usd"] == pytest.approx(5.0)
    assert get("pseudo_rag", "S2 ")["usd"] == pytest.approx(6.0 / 8 + 0.4)
    assert get("pseudo_rag", "S4")["usd"] == pytest.approx(6.0 + 5 * 0.4)
    assert get("pseudo_rag", "S3")["usd"] == pytest.approx(6.0 + 0.4 + 0.24 + 0.06)
    assert get("pseudo_rag", "S1")["latency_median_s"] == pytest.approx(7)
    assert get("dense_k5", "S1")["latency_median_s"] is None
    assert get("none", "S3")["usd"] is None
    assert get("pseudo_rag", "S1")["breakeven_judgments_vs_full"] == pytest.approx(6.0 / (5.0 - 0.4))
    # fine-tuned members on the full document are estimated from GPT-5 mini's tokens minus the format gap
    p_in = 18000 - (400 - 230)
    est = sum((p_in * config.PRICES_USD_PER_M[k]["input"] + config.PRICES_USD_PER_M[k]["output"]) / 1e6
              for k in ("ft-gpt-4.1-mini", "ft-gpt-4.1-nano"))
    assert get("full", "S3")["usd"] == pytest.approx(1000 * (0.005 + est))


def test_write_csv_refuses_cited_and_unknown_names(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "OUT", tmp_path / "out")
    monkeypatch.setattr(R, "CITED", tmp_path / "cited")
    (tmp_path / "cited").mkdir()
    with pytest.raises(ValueError):
        R.write_csv("significance.csv", [{"a": 1}])
    (tmp_path / "cited" / "ci_grouped.csv").write_text("x\n")
    with pytest.raises(RuntimeError):
        R.write_csv("ci_grouped.csv", [{"a": 1}])
    path = R.write_csv("pipeline_cost.csv", [{"a": 1.23456, "p_x": 0.000123456, "b": None}])
    assert path.read_text().splitlines() == ["a,p_x,b", "1.2346,0.0001235,"]


def test_normalised_features_use_the_generator_statistics():
    ex = {"index": "en-val-0", "output_logits": [10.0, 20.0, 30.0, 40.0], "output_tokens": list("abcd")}
    f = R.norm_features(ex, (25.0, 10.0, 21.0))
    assert f[logits.FEATURES.index("mean")] == pytest.approx(0.0)
    assert f[logits.FEATURES.index("min")] == pytest.approx(-1.5)
    assert f[logits.FEATURES.index("frac_below_15")] == pytest.approx(0.5)  # 10 and 20 are below 21
    assert f[logits.FEATURES.index("n_tokens")] == 4


def test_threshold_variant_changes_only_the_frac_feature():
    ex = {"index": "en-val-0", "output_logits": [10.0, 14.0, 18.0, 30.0], "output_tokens": list("abcd")}
    raw = logits.features(ex)
    t20 = R.feature_variant(ex, "english", "T=20")
    k = logits.FEATURES.index("frac_below_15")
    assert raw[k] == pytest.approx(0.5) and t20[k] == pytest.approx(0.75)
    assert [v for i, v in enumerate(t20) if i != k] == [v for i, v in enumerate(raw) if i != k]
    assert len(R.feature_variant(ex, "english", "no_frac")) == len(logits.FEATURES) - 1
    with pytest.raises(ValueError):
        R.feature_variant(ex, "english", "bogus")


def test_generator_indicator_variants(monkeypatch):
    monkeypatch.setattr(R, "generators", lambda lang: ["gen-a", "gen-b"])
    ex = {"index": "en-val-0", "model_id": "gen-b", "output_logits": [10.0, 20.0], "output_tokens": ["a", "b"]}
    assert R.feature_variant(ex, "english", "gen") == [0.0]
    assert R.feature_variant(ex, "english", "raw+gen") == logits.features(ex) + [0.0]

"""Recompute paired cluster contrasts and check the accompanying measurements."""
from pathlib import Path
import itertools
import json
import numpy as np
import pandas as pd

D = Path(__file__).resolve().parents[1] / "data"
if not __debug__:
    raise RuntimeError("Enable assertions for verification")


def table(name):
    return pd.read_csv(D / (name + ".csv"), float_precision="round_trip")


def prediction(summary, sample, n, comparisons):
    frame = table("ql_held_out_losses_" + sample)
    models = ["scalar", "motifs", "genome", "fused", "unsup"]
    assert len(frame) == n and not frame.duplicated(["lang", "cluster"]).any()
    x = frame[models].to_numpy()
    assert np.isfinite(x).all() and x.min() >= 0
    folds = summary["folds"]
    assert len(folds) == n
    assert sorted((f["lang"], f["cluster"]) for f in folds) == sorted(zip(frame.lang, frame.cluster))
    assert all(f["drift"] == 0 for f in folds)
    assert sum(f["held_out"] for f in folds) == (354 if n == 154 else 940)
    cv = summary["cv"]
    for row in cv:
        keys = summary["fit_indices"][row["tag"]]
        assert len(keys) == row["codebook_uses"] and len(set(keys)) == row["distinct_fits"]
        assert row["probability_drift"] == row["split_violations"] == 0
        assert row["labels_changed"] == row["rows"]
    fits = sum(row["distinct_fits"] for row in cv)
    assert fits == (675 if n == 154 else 3079)
    assert summary["seed"] == 20261229
    # Each multinomial row gives the multiplicities of one resample of n clusters.
    rng = np.random.default_rng(summary["seed"])
    boot = rng.multinomial(n, np.ones(n) / n, size=10000) @ x / n
    for left, right, expected in comparisons:
        i, j = models.index(left), models.index(right)
        ci = np.quantile(boot[:, i] - boot[:, j], [.025, .975])
        observed = np.r_[(x[:, i] - x[:, j]).mean(), ci]
        np.testing.assert_array_equal(np.round(observed, 3), expected)
        print(f"{left} minus {right} = {observed[0]:+.3f} nats [{ci[0]:.3f}, {ci[1]:.3f}]")
    print(f"Paired bootstrap passed for {n} clusters, 10000 draws. Recorded drift 0.0, {fits} distinct fits.")


def main():
    s = json.loads((D / "ql_carrier_summary.json").read_bytes())
    pairs = table("ql_carrier_unsupervised_and_motifs")
    assert len(pairs) == 129
    for k, expected in [(24, [-38.87, -69.04, -45.10]), (39, [-34.65, -64.93, -39.58]),
                        (48, [-33.31, -58.44, -28.49])]:
        g = pairs[pairs.K == k]
        en, zh = [g[g.group == group] for group in ("P1A", "P2A")]
        fam = zh.groupby("family").mean(numeric_only=True)
        assert (len(en), len(zh), len(fam)) == (21, 22, 7)
        changes = [100 * (b.mean() / a.mean() - 1) for a, b in
                   [(en.marks, en.ortho), (zh.marks, zh.fixed), (fam.marks, fam.fixed)]]
        np.testing.assert_array_equal(np.round(changes, 2), expected)
        for stream in ("marks", "fixed"):
            a = np.array(s["retrieval"][str(k) + "_" + stream])
            ix = np.arange(7)
            assert a.shape == (7, 7)
            assert sum(a.argmin(1) == ix) == (7 if k == 39 or stream == "marks" else 6)
            costs = a[ix, list(itertools.permutations(ix))].sum(axis=1)
            assert len(costs) == 5040 and sum(costs <= a.trace() + 1e-12) == 1
    v = pd.DataFrame(s["variance"])
    levels = v[(v.K == 39) & (v.domain == "disjoint")].set_index("level")
    np.testing.assert_allclose(levels.share.cumsum(), levels.cumulative)
    assert round(100 * levels.loc["id", "share"], 3) == .075
    stops = pd.DataFrame(s["full_insertion"])
    assert len(stops) == stops.key.nunique() == 940 and stops.n.sum() == 26360539
    assert (stops[["F_L", "F_S", "F_unsup", "F_rule"]] == 0).all().all()
    zh = pairs[(pairs.K == 39) & (pairs.group == "P2A")]
    for stream in ("marks", "fixed"):
        np.testing.assert_allclose(zh["LS_" + stream], (zh["L_" + stream] + zh["S_" + stream]) / 2)
    assert round(100 * (zh.LS_fixed.mean() / zh.LS_marks.mean() - 1), 2) == -44.14
    lao = zh[zh.name.str.startswith("Laozi")]
    means = lao.groupby(lao.name.str[-2:]).mean(numeric_only=True)
    assert len(lao) == 9 and set(means.index) == {"BR", "BS", "SR"}
    expected = pd.DataFrame(s["laozi"]).set_index("carriers")
    np.testing.assert_allclose(means.loc[expected.index, expected.columns], expected)
    assert (means.LS_fixed < means.LS_marks).all()
    print("K=39 English -34.65%, Chinese -64.93%, equal-family -39.58%, retrieval 7/7 (p=1/5040)")
    print("Witness share 0.075%, 26,360,539 units, fixed drift 0.000000 nats, Chinese LS -44.14%")
    prediction(s, "carrier", 671, [
        ("scalar", "unsup", [1.209, 1.114, 1.305]),
        ("scalar", "motifs", [.254, .165, .345]),
        ("motifs", "genome", [1.011, .936, 1.086]),
    ])


if __name__ == "__main__":
    main()

"""Refit the paper from published measurements. No source-text access is needed."""

import os

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import argparse, itertools, json, tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import binomtest
from scipy.special import softmax, logsumexp
from scipy.linalg import cho_factor, cho_solve
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from syntactic_genome_tokenizer import jsd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data"


def table(name):
    return pd.read_csv(D / (name + ".csv"))


def save(folder, name, rows):
    pd.DataFrame(rows).to_csv(folder / (name + ".csv"), index=False, lineterminator="\n")


def summaries(dest, df, f):
    rng = np.random.default_rng(20261229)
    w = table("witness_metrics").set_index("key")
    d = df.join(w, rsuffix="_metric").join(
        table("tcp_telemetry").set_index("key")[["EOLhyphen_rate"]]
    )
    a = table("pair_divergences")

    def vec(i, k):
        return f[i + "_" + k].astype(float, copy=False)

    def boot(x):
        x = np.array(x)
        return np.quantile(rng.choice(x, (2000, len(x))).mean(1), [0.025, 0.975])

    def flip(x):
        x = np.asarray(x)
        n = len(x)
        obs = abs(x.sum())
        z = 0
        if n <= 22:
            # meet in the middle for exact two-tailed sign enumeration
            if obs <= 1e-12:
                return 1.0

            def sums(y):
                u = np.zeros(1)
                for v in y:
                    u = np.r_[u - v, u + v]
                return u

            l = sums(x[: n // 2])
            r = np.sort(sums(x[n // 2 :]))
            return float(2 * np.searchsorted(r, -obs + 1e-12 - l, side="right").sum() / 2**n)
        for i in range(100):
            z += (abs(rng.choice([-1.0, 1.0], (1000, n)) @ x) >= obs - 1e-12).sum()
        return (z + 1) / 100001

    summ = []
    for g, b in a.groupby("group"):
        for k in b.columns[4:]:
            if b[k].isna().all():
                continue
            l, h = boot(b[k])
            summ.append(dict(group=g, metric=k, mean=b[k].mean(), lo=l, hi=h, n=len(b)))
        for k, j in [
            ("II", "I"),
            ("I", "F"),
            ("II", "F"),
            ("F", "O"),
            ("II", "O"),
            ("early", "reset"),
            ("promoted", "reset"),
            ("early", "promoted"),
            ("II", "D512"),
        ]:
            x = b[k] - b[j]
            if x.isna().any():
                continue
            l, h = boot(x)
            nz = x[abs(x) > 1e-12]
            summ.append(
                dict(
                    group=g,
                    metric=k + "-" + j,
                    mean=x.mean(),
                    lo=l,
                    hi=h,
                    n=len(x),
                    sign_p=binomtest(int((nz > 0).sum()), len(nz)).pvalue,
                    flip_p=flip(x),
                    ties=len(x) - len(nz),
                )
            )
    save(dest, "paired_inference", summ)
    macro = []
    for g, u in d[d.group.isin(["P1B", "P2B"])].groupby("period"):
        for k in (
            ["particles", "visible", "cadence", "finals", "openers"]
            if g.startswith("Z")
            else ["sent_len_mean", "R", "All", "EOLhyphen_rate"]
        ):
            v = u[k].dropna()
            if len(v):
                lo, hi = boot(v)
                macro.append(dict(period=g, metric=k, mean=v.mean(), lo=lo, hi=hi, n=len(v)))
    save(dest, "macro", macro)
    # Calendar blocks shared by treated and comparison authors
    q = d[d.group == "P3"].copy()
    q["post"] = q.year >= 1897
    q["Fdrift"] = 0.0
    for au, r in q.groupby("author"):
        pre = r[~r.post].index
        center = np.mean([vec(i, "F") for i in pre], axis=0)
        for i in r.index:
            q.loc[i, "Fdrift"] = jsd(vec(i, "F"), center)
    q["block"] = pd.cut(q.year, [1868, 1879, 1889, 1896, 1905, 1916]).astype(str)
    metrics = ["sent_len_mean", "slots4_6", "slots19_20", "slots11_13", "Fdrift"]
    save(dest, "career_panel", q[["author", "year", "post", "block"] + metrics].reset_index())
    did = []
    sh = []
    for who, cut in [("James", 1897), ("Twain", 1897), ("Twain", 1874)]:
        z = q[~q.author.str.startswith("James" if who == "Twain" else "Twain")].copy()
        z["target"] = z.author.str.startswith(who)
        z["post"] = z.year >= cut
        for k in metrics:
            ch = z.groupby(["author", "post"])[k].mean().unstack()
            for au, row in ch.iterrows():
                sh.append(
                    dict(target=who, cut=cut, author=au, metric=k, shift=row[True] - row[False])
                )
            A = pd.get_dummies(z.author, dtype=float)
            P = pd.get_dummies(z.block, drop_first=True, dtype=float)
            base = np.c_[A, P]
            if cut == 1874:
                base = np.c_[base, z.post]
            for trend in [False, True]:
                X = np.c_[base, A.mul(z.year - 1897, axis=0)] if trend else base
                X = np.c_[X, z.target & z.post].astype(float)
                mod = sm.OLS(z[k].values, X).fit(
                    cov_type="cluster", cov_kwds={"groups": z.author.to_numpy()}, use_t=True
                )
                did.append(
                    dict(
                        author=who,
                        cut=cut,
                        metric=k,
                        trend=trend,
                        n=len(z),
                        rank=np.linalg.matrix_rank(X),
                        columns=X.shape[1],
                        beta=mod.params[-1],
                        se=mod.bse[-1],
                        lo=mod.conf_int()[-1, 0],
                        hi=mod.conf_int()[-1, 1],
                    )
                )
    save(dest, "career_did", did)
    save(dest, "career_changes", sh)
    # Exact Poisson-binomial end test under independent rotations within each numbered line

    ss = table("slip_particle_counts")
    out = []
    for tag, u in [("all", ss), *reversed(list(ss.groupby("bundle")))]:
        p = np.ones(1)
        hits = int(u.terminal_closer.sum())
        for prob in u.closing_particles / u.length:
            p = np.convolve(p, [1 - prob, prob])
        exp = np.arange(len(p)) @ p
        label = "all" if tag == "all" else "甲乙丙"[tag - 1]
        out.append(
            dict(
                bundle=label,
                n=len(u),
                chars=u.length.mean(),
                hits=hits,
                expected=exp,
                two_sided=min(
                    1.0, p[abs(np.arange(len(p)) - exp) >= abs(hits - exp) - 1e-12].sum()
                ),
            )
        )
    save(dest, "slip_test", out)
    # Equal-weight family estimates and exhaustive one-to-one assignments.
    # Sensitivity to repeated families
    rng = np.random.default_rng(4223)
    out = []
    for g, col in [("P1A", "O"), ("P2A", "F")]:
        z = a[a.group == g].copy()
        z["unit"] = z.left.map(d.cluster if g == "P1A" else d.family)
        z["drop"] = z.II - z[col]
        u = z.groupby("unit")["drop"].mean().values
        ci = np.quantile(rng.choice(u, (10000, len(u))).mean(1), [0.025, 0.975])
        signs = np.arange(1 << len(u))[:, None] >> np.arange(len(u)) & 1
        out.append(
            dict(
                group=g,
                n_units=len(u),
                mean=u.mean(),
                lo=ci[0],
                hi=ci[1],
                p=np.mean(abs((2 * signs - 1) @ u) >= abs(u.sum()) - 1e-12),
            )
        )
    save(dest, "family_sensitivity", out)

    mat = []
    for k in ["II", "I", "F"]:
        m = table("family_matrix_" + k).set_index("Unnamed: 0")
        assert list(m.index) == list(m.columns)
        M = m.to_numpy()
        b = range(len(M))
        vv = [M[np.arange(len(b)), list(p)].sum() for p in itertools.permutations(range(len(b)))]
        mat.append(
            dict(
                ruler=k,
                families=len(b),
                top1=int((M.argmin(1) == np.arange(len(b))).sum()),
                perms=len(vv),
                p=np.mean(np.asarray(vv) <= M.trace() + 1e-12),
                distance=M.trace(),
            )
        )
    save(dest, "family_retrieval", mat)
    # Counterfactual label swaps within journal-year pair. Test squared centroid difference.
    deltas = np.load(D / "digital_deltas.npz")
    p4 = []
    for g in ["P4A", "P4B"]:
        sub = a[a.group == g]
        n = len(sub)
        for k in ["II", "I", "F", "D512"]:
            V = deltas[g + "_" + k + "_delta"].astype(float, copy=False)
            G = V @ V.T / n**2
            obs = G.sum()
            count = 0
            seed = 20261229
            gen = np.random.default_rng(seed)
            for j in range(100):
                s = gen.choice([-1.0, 1.0], (1000, n))
                v = ((s @ G) * s).sum(1)
                count += int(np.count_nonzero(v >= obs - 1e-12))
            p4.append(
                dict(
                    group=g,
                    ruler=k,
                    n=n,
                    statistic=obs,
                    extreme=count,
                    p=(1 + count) / 100001,
                    draws=100000,
                    seed=seed,
                )
            )
    save(dest, "digital_permutation", p4)
    deltas.close()
    # Nested descriptive variance allocation on square-root probabilities
    vr = []
    for k in ["II", "I", "F"]:
        Z = np.sqrt(np.stack([vec(i, k) for i in df.index]))
        tot = ((Z - Z.mean(0)) ** 2).sum()
        prev = 0.0
        cols = []
        for col in ["lang", "regime", "period", "cluster", "family", "key"]:
            cols.append(col)
            inds = df.reset_index().groupby(cols).indices
            rem = sum(((Z[u] - Z[u].mean(0)) ** 2).sum() for u in inds.values() if len(u) > 1)
            val = 1 - rem / tot
            vr.append(dict(ruler=k, level=col, increment=val - prev, cumulative=val, n=len(inds)))
            prev = val
    save(dest, "variance", vr)


def cross_validate(dest, df, f):
    # Each outer cluster gets two independent fits, including all tuning folds.
    met = table("witness_metrics").set_index("key").loc[df.index]
    blocks = [np.sqrt(np.array([f[k + "_" + j] for k in df.index])) for j in ["II", "I", "F"]]
    K = sum(x @ x.T for x in blocks) / 3
    scalars = ["sent_len_mean", "punct", "slots4_6", "slots19_20", "slots11_13"]
    X = np.log1p(met[scalars].values)
    Y, classes = pd.factorize(df.period, sort=True)
    N = len(Y)
    C = len(classes)
    G, groups = pd.factorize(df.cluster, sort=True)
    penalties = [0.05, 0.5, 5.0]
    temps = np.array([0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2])
    one = np.eye(C)

    def pred(train, test, y):
        a = one[y[train]]
        # Hellinger feature centroids under equal view weights
        ka = K[np.ix_(train, train)]
        kt = K[np.ix_(test, train)]
        w = a / a.sum(0)
        cen = 2 * kt @ w - ((ka @ w) * w).sum(0)
        u = X[train]
        v = X[test]
        dist = -(((v[:, None, :] - w.T @ u) / np.maximum(u.std(0), 1e-8)) ** 2)
        r = []
        for p in penalties:
            h = ka.copy(order="F")
            h.flat[:: len(h) + 1] += p
            r.append(
                kt
                @ cho_solve(
                    cho_factor(h, overwrite_a=True, check_finite=False), a, check_finite=False
                )
            )
        return np.stack([*r, cen, *dist.transpose(2, 0, 1)])

    def fold(g):
        test = np.flatnonzero(G == g)
        train = np.flatnonzero(G != g)
        assert not set(G[train]) & set(G[test])
        allruns = []
        for mode in range(2):
            y = Y.copy()
            if mode:
                y[test] = (y[test] + np.random.default_rng(8634 + g).integers(1, C, len(test))) % C
            losses = np.zeros((4 + len(scalars), len(temps)))
            for tr, va in GroupKFold(4).split(train, groups=G[train]):
                t, h = train[tr], train[va]
                assert len(set(y[t])) == C
                z = pred(t, h, y)
                truth = z[:, np.arange(len(h)), y[h]]
                for i, temp in enumerate(temps):
                    losses[:, i] += logsumexp((z - truth[:, :, None]) / temp, axis=2).sum(1)
            logits = pred(train, test, y)
            opts = []
            out = []
            for lo, hi in [(0, 3), (3, 4), (4, len(losses))]:
                a, b = np.unravel_index(losses[lo:hi].argmin(), losses[lo:hi].shape)
                a += lo
                p = softmax(logits[a] / temps[b], axis=1)
                opts.append([int(a), float(temps[b]), float(losses[a, b] / len(train))])
                out.append(p)
            allruns.append(
                dict(
                    group=str(groups[g]),
                    keys=list(df.index[test]),
                    settings=opts,
                    prob=np.array(out).tolist(),
                    decisions=np.argmax(out, axis=2).tolist(),
                )
            )
        return allruns, losses / len(train)

    with threadpool_limits(1), ThreadPoolExecutor(5) as pool:
        ans = list(pool.map(fold, range(len(groups))))
    drift = sum(a != b for (a, b), losses in ans)
    report = dict(clusters=len(groups), drift=drift, realizations=N)
    (dest / "scramble.json").write_text(json.dumps(report), encoding="utf8")
    if drift or len(groups) != 671:
        raise ValueError(report)
    ps = np.zeros((3, N, C))
    for (r, _), l in ans:
        ps[:, df.index.get_indexer(r["keys"]), :] = r["prob"]
    assert np.allclose(ps.sum(2), 1)
    loss = -np.log(ps[:, np.arange(N), Y])
    acc = (ps.argmax(2) == Y) * 100.0
    res = []
    ds = pd.DataFrame(dict(group=G, y=Y, key=df.index))
    for j, n in enumerate(["ridge", "equal", "scalar"]):
        ds[n + "_nll"] = loss[j]
        ds[n + "_hit"] = acc[j]
    save(dest, "outer_predictions", ds)
    cells = ds.drop(columns="key").groupby(["group", "y"]).mean().reset_index()
    save(dest, "cluster_class_scores", cells)
    # Macro-average accuracy across class means of cluster-class cells. Log loss averages by cluster.
    baz = ds.drop(columns=["key", "y"]).groupby("group").mean()
    for alt in ["scalar", "equal"]:
        for metric in ["loss", "accuracy"]:
            rng = np.random.default_rng(729)
            samp = []
            if metric == "loss":
                D = (baz[alt + "_nll"] - baz.ridge_nll).values[:, None]
                den = np.ones_like(D)
            else:
                D = np.zeros((len(groups), C))
                den = D.copy()
                D[cells.group, cells.y] = cells.ridge_hit - cells[alt + "_hit"]
                den[cells.group, cells.y] = 1
            while len(samp) < 10000:
                w = rng.multinomial(len(groups), np.ones(len(groups)) / len(groups), size=100)
                w = w[(w @ den > 0).all(1)]
                samp.extend(((w @ D) / (w @ den)).mean(1))
            samp = samp[:10000]
            gain = (D.sum(0) / den.sum(0)).mean()
            lo, hi = np.quantile(samp, [0.025, 0.975])
            res.append(dict(baseline=alt, metric=metric, gain=gain, lo=lo, hi=hi))
    save(dest, "prediction_gains", res)
    scores = ds
    s = []
    for k in ["ridge", "scalar", "equal"]:
        s.append(
            dict(
                model=k,
                nll=scores.groupby("group")[k + "_nll"].mean().mean(),
                accuracy=scores.groupby(["group", "y"])[k + "_hit"]
                .mean()
                .groupby("y")
                .mean()
                .mean(),
            )
        )
    save(dest, "model_scores", s)


def render(dest):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    from matplotlib.ticker import MaxNLocator

    mpl.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 8.5,
            "pdf.fonttype": 42,
            "axes.linewidth": 0.75,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.labelsize": 9,
            "axes.edgecolor": "#5D6D7E",
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "lines.linewidth": 1.3,
            "lines.markersize": 4,
            "axes.unicode_minus": False,
            "axes.labelcolor": "#253748",
            "text.color": "#1A2C3A",
            "xtick.color": "#253748",
            "ytick.color": "#253748",
        }
    )
    N, R, J, O, S = "#1B4F72", "#B03A2E", "#117864", "#9C640C", "#5D6D7E"

    def read(x):
        return (
            table(x)
            if x in ("pair_divergences", "perturbations")
            else pd.read_csv(dest / (x + ".csv"))
        )

    mac = read("macro").pivot(index="period", columns="metric", values="mean")
    pairs = read("pair_divergences")
    summary = read("paired_inference").set_index(["group", "metric"])
    W = 159.2 * 72 / 25.4
    H = 438
    fig = None

    def label(x, y, s, c="#1A2C3A", size=8.5, b=False, ha="left"):
        fig.text(
            x / W,
            1 - y / H,
            s,
            va="center",
            ha=ha,
            color=c,
            weight="bold" if b else "normal",
            fontsize=size,
        )

    def plate(titles):
        nonlocal fig
        fig = plt.figure(figsize=(W / 72, H / 72))
        for i, (a, t, sub) in enumerate(zip("abcd", titles[::2], titles[1::2])):
            x = 6 + 226 * (i % 2)
            y = 12 + 217 * (i // 2)
            label(x, y, a, N, 12, True)
            label(x + 14, y, t, N, 10.5, True)
            label(x + 14, y + 14, sub, S, 8.5)

    def axis(x, y, w, h, grid="y"):
        a = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
        a.set_axisbelow(True)
        if grid:
            a.grid(axis=grid, color="#DCE3E7", lw=0.45)
        return a

    def dots(a, x, rows, c, fmt="o"):
        m = rows["mean"].values
        a.errorbar(
            x,
            m,
            yerr=[m - rows.lo.values, rows.hi.values - m],
            fmt=fmt,
            color=c,
            elinewidth=1.2,
            capsize=2.3,
            markeredgewidth=1.1,
        )

    def finish(stem):
        f = str(dest / "figures" / stem)
        fig.savefig(f + ".pdf", metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(f + ".png", dpi=600)
        plt.close(fig)

    plate(
        [
            "English print, 1477–1922",
            "Mean words per sentence in 312 prose works",
            "The same book in two editions",
            "21 aligned EEBO and Gutenberg pairs",
            "Career changes around 1897",
            "Words per sentence after masking quotations",
            "Digital editions and article formats",
            "Mean divergence with 95% pair intervals",
        ]
    )
    a = axis(32, 57, 179, 83)
    u = mac.iloc[:6]
    x = np.arange(6)
    for y, c, fmt in [("sent_len_mean", N, "o-"), ("R", R, "s--")]:
        a.plot(x, u[y], fmt, color=c)
    label(31, 42, "Original stops", N, 8.5, True)
    label(104, 42, "Clause stops promoted", R, 8.5, True)
    a.set(xlim=(-0.36, 5.36), ylim=(15, 45), yticks=[15, 25, 35, 45], xticks=[])
    a.axvline(2.5, color=S, ls=":", lw=0.7)
    a = axis(32, 153, 179, 25, None)
    a.bar(x[:3], u.EOLhyphen_rate.iloc[:3], color=J, width=0.53)
    a.set(
        xlim=(-0.36, 5.36),
        ylim=(0, 32),
        yticks=[0, 30],
        xticks=x,
        xticklabels=[
            "1477\n1559",
            "1560\n1629",
            "1630\n1700",
            "1701\n1799",
            "1800\n1869",
            "1870\n1922",
        ],
    )
    label(126, 157, "Line-end hyphens", J, 8, True)
    label(126, 169, "per 1,000 words", J, 8)
    label(32, 209, "EEBO-TCP", S, 8)
    label(127, 209, "Gutenberg", S, 8)
    a = axis(262, 57, 177, 121)
    cols = ["II", "I", "F", "O"]
    x = np.arange(4)
    for v in pairs[pairs.group == "P1A"][cols].values:
        a.plot(x, v, color="#ADBCC6", lw=0.65)
    z = summary.loc["P1A"].loc[cols]
    dots(a, x, z, N, "o-")
    a.set(
        xlim=(-0.28, 3.28),
        ylim=(0, 0.16),
        yticks=[0, 0.04, 0.08, 0.12, 0.16],
        xticks=x,
        xticklabels=["Marks", "No marks", "Fixed 64", "Normalized\nfixed 64"],
    )
    label(247, 42, "JSD (nats)", S)
    label(316, 42, "Mean and 95% CI", N, 8.5, True)
    label(246, 209, "Each grey line represents one book.", S, 8)
    a = axis(67, 270, 145, 126, "x")
    a.axvline(0, color=S, lw=0.85)
    a.set(
        ylim=(-0.6, 5.65),
        xlim=(-20, 20),
        xticks=[-20, -10, 0, 10, 20],
        yticks=range(6),
        yticklabels=["+ trend", "Fixed effects", "Raw shift"] * 2,
    )
    h = read("career_did")
    s = read("career_changes")
    for i, (au, c) in enumerate([("Twain", R), ("James", N)]):
        r = h[(h.author == au) & (h.cut == 1897) & (h.metric == "sent_len_mean")]
        y = i * 3
        a.plot(
            s[
                (s.target == au)
                & (s.cut == 1897)
                & s.author.str.startswith(au)
                & (s.metric == "sent_len_mean")
            ]["shift"].iloc[0],
            y + 2,
            "D",
            color=c,
        )
        for j, row in enumerate(r.itertuples()):
            a.errorbar(
                row.beta,
                y + 1 - j,
                xerr=[[row.beta - row.lo], [row.hi - row.beta]],
                fmt="o",
                color=c,
                capsize=2.5,
            )
    a.axhline(2.5, color="#B8C6D0", lw=0.6)
    label(20, 259, "Henry James", N, 8.5, True)
    label(104, 259, "Mark Twain", R, 8.5, True)
    label(21, 426, "DiD compares each author with ten peers.", S, 8)
    a = axis(262, 283, 177, 113)
    x = np.arange(4)
    cols = ["II", "I", "F", "D512"]
    for i, (g, c) in enumerate([("P4A", N), ("P4B", R)]):
        z = summary.loc[g].loc[cols]
        dots(a, x + (i - 0.5) * 0.17, z, c, ["o", "s"][i])
    a.set(
        xlim=(-0.4, 3.4),
        ylim=(0, 0.33),
        yticks=[0, 0.1, 0.2, 0.3],
        xticks=x,
        xticklabels=["Marks", "No marks", "Fixed 64", "First 512"],
    )
    label(246, 258, "arXiv TeX and journal XML (54 pairs)", N, 8.5, True)
    label(246, 271, "Short and long articles (100 pairs)", R, 8.5, True)
    label(246, 426, "JSD in nats. First 512 uses eight 64-word windows.", S, 8)
    finish("Fig1_Print_Typesetting_and_CrossCarrier_Pairs")
    plate(
        [
            "Chinese texts by transmission period",
            "199 texts from c. 305 BCE to 1940 CE",
            "Aligned Chinese passages",
            "22 comparisons across seven text families",
            "Variance and punctuation sensitivity",
            "Share of total variation at each nested level (%)",
            "Held-out prediction of 18 cohorts",
            "671 author or family clusters, 95% intervals",
        ]
    )
    a = axis(32, 70, 179, 107)
    x = np.arange(5)
    u = mac.iloc[6:]
    for v, c, fmt, scale in [
        ("particles", N, "o-", 1),
        ("cadence", J, "s--", 1),
        ("visible", R, "^:", 0.1),
    ]:
        a.plot(x, u[v] * scale, fmt, color=c)
    a.set(
        xticks=x,
        xticklabels=["Slips\nand silk", "Scroll", "Block\nprint", "Movable\ntype", "New\nstops"],
        yticks=[0, 10, 20, 30, 40],
        ylim=(0, 44),
        xlim=(-0.28, 4.28),
    )
    label(20, 41, "Particles per 1,000 Han", N, 8.5, True)
    label(20, 55, "Four-Han spans (%)", J, 8.5, True)
    label(116, 55, "Marks per 100 Han", R, 8.5, True)
    label(20, 208, "Visible marks reflect editorial punctuation.", S, 8)
    a = axis(306, 55, 132, 127, "x")
    z = pairs[pairs.group == "P2A"]
    sets = [
        [0, 3, 6],
        [1, 4, 7],
        [2, 5, 8],
        [9, 12],
        [10, 11, 13, 14],
        [20, 21],
        [15],
        [16, 17, 18, 19],
    ]
    for j, u in enumerate(sets):
        v = z.iloc[u][["II", "F"]].mean().values
        a.plot(v, [7 - j + 0.14, 7 - j - 0.14], color="#9DAEB9", lw=1.2)
        for k, col in enumerate([R, N]):
            a.plot(v[k], 7 - j + 0.14 - 0.28 * k, "os"[k], color=col, ms=4.5)
    a.set(
        xlim=(-0.012, 0.31),
        ylim=(-0.6, 7.6),
        xticks=[0, 0.1, 0.2, 0.3],
        yticks=range(8),
        yticklabels=[
            "Yizhoushu",
            "Jinteng",
            "Ziyi",
            "Silk vs received",
            "Silk A vs B",
            "Silk vs Wang Bi",
            "Slip vs Wang Bi",
            "Slip vs silk",
        ],
    )
    label(246, 41, "Marks", R, 8.5, True)
    label(303, 41, "96 Han", N, 8.5, True)
    label(366, 41, "JSD (nats)", S)
    label(245, 208, "Laozi bundles (rows 1–3) and books (4–5).", S, 8)
    vr = (
        read("variance").pivot(index="level", columns="ruler", values="increment")[["II", "I", "F"]]
        * 100
    )
    pt = read("perturbations").groupby("lang")[["II", "I", "F"]].mean()
    for x, c, t in zip([106, 149, 193], [N, J, R], ["Marks", "No marks", "Fixed"]):
        label(x, 263, t, c, 8.5, True, "center")
    for j, (k, t) in enumerate(
        zip(
            ["lang", "regime", "period", "cluster", "family", "key", "en", "zh"],
            [
                "Language",
                "Collection",
                "Cohort",
                "Author or family",
                "Work",
                "Witness",
                "English",
                "Chinese",
            ],
        )
    ):
        y = 280 + 15 * j + (25 if j > 5 else 0)
        label(17, y, t, size=8.5)
        for x, v in zip([106, 149, 193], (vr if j < 6 else pt).loc[k]):
            label(
                x,
                y,
                f"{v:.1f}" if j < 6 else f"{v:.3f}",
                N if v >= 20 or v == 0 else "#253748",
                8.5,
                v >= 20 or v == 0,
                "center",
            )
    label(17, 378, "Mean JSD after adding stops (nats)", S, 8.5, True)
    label(17, 427, "Fixed windows use 64 words or 96 Han characters.", S, 8)
    pred = read("prediction_gains")
    for j, (k, t) in enumerate(
        [("loss", "Log-loss reduction (nats)"), ("accuracy", "Balanced accuracy gain (pp)")]
    ):
        z = pred[pred.metric == k]
        label(246, 261 + j * 80, t, N, 9, True)
        a = axis(309, 272 + j * 80, 126, 43, "x")
        a.axvline(0, color=S, lw=0.7)
        for i, r in enumerate(z.itertuples()):
            a.errorbar(
                r.gain,
                1 - i,
                xerr=[[r.gain - r.lo], [r.hi - r.gain]],
                fmt="o",
                color=[N, J][i],
                capsize=2,
            )
        a.set(ylim=(-0.55, 1.55), yticks=[0, 1], yticklabels=["Equal weights", "Best scalar"])
        a.xaxis.set_major_locator(MaxNLocator(4))
        a.margins(x=0.12)
    label(246, 427, "Scrambling test labels changed no probabilities.", S, 8)
    finish("Fig2_Chinese_Carriers_and_Global_Decoupling")


def reproduce(dest):
    dest = dest.resolve()
    if dest == ROOT or D in (dest, *dest.parents) or (ROOT / "figures") in (dest, *dest.parents):
        raise ValueError("Choose a separate output directory")
    (dest / "figures").mkdir(parents=True, exist_ok=True)
    df = table("Witness_inventory").set_index("key")
    with np.load(D / "genomes.npz") as f, threadpool_limits(1):
        summaries(dest, df, f)
        cross_validate(dest, df, f)
    with tempfile.TemporaryDirectory() as cache:
        os.environ["MPLCONFIGDIR"] = cache
        render(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", "--out", type=Path, default=ROOT / "reproduced")
    reproduce(parser.parse_args().output)

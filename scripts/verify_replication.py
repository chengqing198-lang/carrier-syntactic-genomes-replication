"""Verify checksums, provenance, numerical replay and vector artwork offline."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
from xml.etree import ElementTree
import numpy as np
import pandas as pd
import pymupdf as pdf
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data"
TABLES = """macro paired_inference family_sensitivity family_retrieval slip_test career_panel
career_did career_changes digital_permutation variance outer_predictions
cluster_class_scores model_scores prediction_gains""".split()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checksums():
    lines = (ROOT / "SHA256SUMS.txt").read_text("utf8").splitlines()
    entries = dict(line.split("  ", 1)[::-1] for line in lines)
    assert len(entries) == len(lines) and entries
    for name, h in entries.items():
        p = ROOT / name
        assert ROOT in p.resolve().parents and p.stat().st_size < 20_000_000
        assert digest(p) == h, name
    for folder in ("data", "scripts", "tests", "figures"):
        for p in (ROOT / folder).rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts:
                assert p.relative_to(ROOT).as_posix() in entries, p
    return len(entries)


def read(n, folder=D):
    return pd.read_csv(folder / (n + ".csv"), float_precision="round_trip")


def inventory():
    df = read("Witness_inventory").set_index("key")
    rights = read("Source_rights_screened_subset")
    assert len(df) == df.index.nunique() == df.body_sha256.nunique() == 940
    assert df.cluster.nunique() == 671 and df.period.nunique() == 18
    assert len(rights) == 741 and set(rights.key) == set(df.index[df.lang == "en"])
    assert df.groupby("family").cluster.nunique().max() == 1
    assert df.groupby("author").cluster.nunique().max() == 1
    manifest = D / "carrier_corpus_manifest.json"
    rows = json.loads(manifest.read_bytes())
    assert len(rows) == len(df)
    for row in rows:
        r = df.loc[row["key"]]
        assert all(
            row[k] == r[k]
            for k in ("period", "cluster", "family", "body_sha256", "sha256", "title")
        )
    cert = json.loads((D / "sibling_disjointness_summary.json").read_bytes())
    assert cert["manifest_sha256"] == digest(manifest)
    assert (cert["witnesses"], cert["n_lit"], cert["n_papers"]) == (940, 354, 102245)
    fields = {"literary_ids", "literary_titles", "body_hash", "paper_ids_dois_pre"}
    assert cert["counts"] == dict.fromkeys(fields, 0)
    assert cert["intersection"] == dict.fromkeys(fields, [])
    master = json.loads((D / "empirical_master_public.json").read_bytes())
    assert master["certificate"] == cert
    for key, folder in [("tables", D), ("figures", ROOT / "figures")]:
        for n, h in master[key].items():
            assert digest(folder / n) == h
    leak = json.loads((D / "leakage_summary.json").read_bytes())
    assert leak["decision_drift"] == leak["probability_drift"] == 0
    assert leak["clusters"] == 671 and len(set(leak["hashes"])) == 1
    assert sorted(df.period.unique()) == leak["classes"]
    metrics = read("witness_metrics").set_index("key").loc[df.index]
    units = df.units.fillna(metrics.tokens)
    med = units.groupby(df.period).median()
    assert med["Journal"] == 4227.5 and med["Long"] == 5142.5
    assert len(read("perturbations")) == 940 and (read("perturbations").F == 0).all()
    slips = read("slip_particle_counts")
    assert list(slips) == ["bundle", "slip_index", "length", "closing_particles", "terminal_closer"]
    assert len(slips) == 71 and all(t.kind in "iu" for t in slips.dtypes)
    assert not slips.duplicated(["bundle", "slip_index"]).any()
    assert slips.bundle.value_counts().to_dict() == {1: 39, 2: 18, 3: 14}
    assert slips.terminal_closer.isin([0, 1]).all() and (slips.length > 0).all()
    assert slips.closing_particles.between(slips.terminal_closer, slips.length).all()
    assert abs((slips.closing_particles / slips.length).sum() - 3.0070132742169733) < 1e-13
    pairs = read("pair_registry")
    assert pairs.group.value_counts().to_dict() == {"P1A": 21, "P2A": 22, "P4A": 54, "P4B": 100}
    cols = ["group", "name", "left", "right"]
    pd.testing.assert_frame_equal(pairs[cols], read("pair_divergences")[cols])
    with np.load(D / "genomes.npz") as z:
        for k in df.index:
            for method, size in [("II", 47), ("I", 39), ("F", 39)]:
                a = z[k + "_" + method]
                assert a.shape == (size**2,) and (a >= 0).all() and abs(a.sum() - 1) < 1e-13, (
                    k,
                    method,
                )


def artwork(dest):
    published = ROOT / "figures"
    files = sorted(published.glob("Fig*.pdf"))
    assert len(files) == 2
    for f in files:
        with zipfile.ZipFile(f.with_name(f.stem + "_Editable.pptx")) as z:
            slide = ElementTree.fromstring(z.read("ppt/slides/slide1.xml"))
            assert not slide.findall(".//{*}pic") and slide.findall(".//{*}t")
            size = ElementTree.fromstring(z.read("ppt/presentation.xml")).find("{*}sldSz")
            assert abs(int(size.get("cx")) / 36000 - 159.2) < 0.01
        texts = []
        for p in (f, dest / "figures" / f.name):
            with pdf.open(p) as doc:
                assert len(doc) == 1
                page = doc[0]
                assert abs(page.rect.width * 25.4 / 72 - 159.2) < 0.005
                assert not page.get_images() and not page.get_image_info() and page.get_drawings()
                fonts = page.get_fonts()
                assert fonts and all("TimesNewRoman" in font[3] for font in fonts)
                texts.append(page.get_text())
                assert "Marks" in texts[-1] and "No marks" in texts[-1]
        assert texts[0] == texts[1]
        with Image.open(f.with_suffix(".png")) as a, Image.open(
            dest / "figures" / (f.stem + ".png")
        ) as b:
            assert a.size == b.size
            assert ImageChops.difference(a.convert("RGB"), b.convert("RGB")).getbbox() is None


def estimates(folder):
    assert set(p.stem for p in folder.glob("*.csv")) == set(TABLES)
    for name in TABLES:
        actual = read(name, folder)
        reference = read(name)
        pd.testing.assert_frame_equal(
            actual, reference, check_exact=False, rtol=0, atol=1e-13, obj=name
        )
    summary = read("paired_inference", folder).set_index(["group", "metric"])["mean"]
    en = summary["P1A", "II-O"]
    zh = 100 * summary["P2A", "II-F"] / summary["P2A", "II"]
    assert round(en, 5) == 0.00526 and round(zh, 2) == 65.84
    family = read("family_sensitivity", folder).set_index("group").loc["P2A"]
    assert family.n_units == 7 and round(family["mean"], 5) == 0.0219
    retrieval = read("family_retrieval", folder)
    assert len(retrieval) == 3 and (retrieval.top1 == 7).all() and (retrieval.families == 7).all()
    assert (retrieval.perms == 5040).all() and (abs(retrieval.p - 1 / 5040) < 1e-15).all()
    slips = read("slip_test", folder).set_index("bundle").loc["all"]
    assert (slips.n, slips.hits) == (71, 4)
    assert abs(slips.expected - 3.0070132742169733) < 1e-13
    assert abs(slips.two_sided - 0.7604379195469874) < 1e-13
    did = read("career_did", folder)
    james = did.loc[
        (did.author == "James") & (did.cut == 1897) & (did.metric == "sent_len_mean") & did.trend,
        "beta",
    ].item()
    assert round(james, 2) == 11.21
    gain = read("prediction_gains", folder).set_index(["baseline", "metric"]).gain
    for key, places, value in [
        (("scalar", "loss"), 3, 1.357),
        (("scalar", "accuracy"), 2, 29.02),
        (("equal", "loss"), 4, 0.0804),
        (("equal", "accuracy"), 2, -4.99),
    ]:
        assert round(gain[key], places) == value
    assert json.loads((folder / "scramble.json").read_bytes()) == dict(
        clusters=671, drift=0, realizations=940
    )
    return en, zh, james


def main():
    import verify_ql_v1_1
    verify_ql_v1_1.main()
    if not __debug__:
        raise RuntimeError("Verification requires Python without optimization")
    count = checksums()
    inventory()
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(ROOT / "scripts/reproduce_analyses_and_figures.py"),
                "--output",
                str(folder),
            ],
            check=True,
            cwd=ROOT,
        )
        en, zh, james = estimates(folder)
        artwork(folder)
    print(
        f"REPLICATION_PASS | sha256_files={count} | realizations=940 | clusters=671 | en_reduction={en:+.5f} nats | zh_reduction={zh:.2f}% | james_did={james:+.2f} w | drift=0/671 | vector_figures=2"
    )


if __name__ == "__main__":
    main()

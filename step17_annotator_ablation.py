#!/usr/bin/env python3
"""Annotator ablation of the TF-IDF SVM for dialect identification.

For every dialect d and every annotator a of d, the SVM of step 06 (same features, C and seed) is trained twice:
  U: without every training serial whose rendering in d was written by a (all ten varieties removed);
  C: without the same number of training serials drawn at random.
Target items are the test items of d written by a. The recall drop C - U on these items is compared with the drop on
the Standard Bangla test items of the same serials, which measures the effect of the removed topics. The difference
of the two drops is the annotator effect; 95% intervals come from a bootstrap over test serials.

Before the folds the SVM is trained on the full training split; it must reproduce step 06 (test macro-F1 86.820
Bangla script, 90.702 romanized).

Usage:
    python step17_annotator_ablation.py --artifacts-dir outputs
Quick test on a small sample:
    python step17_annotator_ablation.py --artifacts-dir outputs --no-install --quick
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step06_classical_classifiers as s6  # noqa: E402

# (first serial, last serial, annotator) per dialect; None = last serial of the corpus
_TWO = [(1, 1500, 1), (1501, 3000, 2), (3001, 4000, 1), (4001, 5000, 2), (5001, 5157, 1), (5158, None, 2)]
ANNOTATOR_RULES = {
    "nkh": [(1, 1000, 1), (1001, 2000, 2), (2001, 3000, 3), (3001, 4000, 4),
            (4001, 4329, 1), (4330, 4657, 2), (4658, 4985, 3), (4986, None, 4)],
    "ctg": [(1, 1000, 1), (1001, 2000, 2), (2001, 3000, 3), (3001, 3772, 1), (3773, 4544, 2), (4545, None, 3)],
    "syl": _TWO, "bar": _TWO, "srj": _TWO, "pab": _TWO, "shr": _TWO, "odh": _TWO, "khl": _TWO,
}
EXPECTED_ANNOTATORS = {"nkh": 4, "ctg": 3, "syl": 2, "bar": 2, "srj": 2, "pab": 2, "shr": 2, "odh": 2, "khl": 2}
EXPECTED_N_SERIALS = 5315
SVM_FEATURES, SVM_C, SVM_SEED = "c2-5_w1-2", 0.3, 13
REPRO_TARGET = {"bn": 86.820, "rom": 90.702}
REPRO_TOL = 0.001
NEEDED = ["numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl", "pandas", "pyarrow"]
log = logging.getLogger("buc")


def read_pins(req: Path) -> dict:
    pins = {}
    for line in req.read_text().splitlines():
        m = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s;#]+)", line.strip())
        if m:
            pins[m.group(1).lower().replace("_", "-")] = m.group(2)
    missing = [k for k in NEEDED if k not in pins]
    if missing:
        raise SystemExit(f"{req} has no pin for {missing}")
    return pins


def version_problems(pins: dict) -> dict:
    out = {}
    for k in NEEDED:
        try:
            have = metadata.version(k)
        except metadata.PackageNotFoundError:
            have = None
        if have != pins[k]:
            out[k] = {"pinned": pins[k], "installed": have}
    return out


def prepare_environment(args) -> dict:
    if sys.version_info[:2] != (3, 12):
        raise SystemExit(f"Python 3.12 required, found {sys.version.split()[0]}")
    req = Path(args.requirements)
    if not req.exists():
        raise SystemExit(f"requirements file not found: {req}")
    pins = read_pins(req)
    problems = version_problems(pins)
    if problems and not args.no_install:
        log.info("installing pinned versions of %s ...", ", ".join(problems))
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("".join(f"{k}=={v}\n" for k, v in pins.items()))
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-c", f.name,
                        *[f"{k}=={pins[k]}" for k in NEEDED]], check=True)
        os.unlink(f.name)
        problems = version_problems(pins)
    if problems and not args.quick:
        raise SystemExit(f"package versions differ from {req}: {problems}")
    log.info("Python %s; %s", sys.version.split()[0], {k: pins[k] for k in NEEDED})
    return {"python": sys.version.split()[0], "requirements": str(req), "versions": {k: pins[k] for k in NEEDED},
            "version_problems": problems}


def annotator_table(serials, n_last: int):
    """Annotator number of every rendering (index serial, one column per dialect)."""
    import pandas as pd
    out = pd.DataFrame(index=pd.Index(serials, name="serial"))
    for d, rules in ANNOTATOR_RULES.items():
        col = pd.Series(0, index=out.index, dtype=int)
        for lo, hi, a in rules:
            hi = n_last if hi is None else hi
            m = (out.index >= lo) & (out.index <= hi)
            if (col[m] != 0).any():
                raise SystemExit(f"{d}: overlapping serial ranges at {lo}-{hi}")
            col[m] = a
        if (col == 0).any():
            raise SystemExit(f"{d}: serials without annotator, e.g. {col.index[col == 0][:5].tolist()}")
        if col.nunique() != EXPECTED_ANNOTATORS[d]:
            raise SystemExit(f"{d}: {col.nunique()} annotators in the rules, expected {EXPECTED_ANNOTATORS[d]}")
        out[d] = col
    return out


def diagnostics(tab, ann, out: Path) -> dict:
    """Sentences per annotator and split; Cramer's V between annotator and category."""
    import numpy as np
    import pandas as pd
    rows, assoc = [], {}
    for d in ANNOTATOR_RULES:
        ct = pd.crosstab(tab["category"], ann[d])
        ct.to_csv(out / f"category_by_annotator_{d}.csv")
        o = ct.to_numpy(dtype=float)
        e = np.outer(o.sum(axis=1), o.sum(axis=0)) / o.sum()
        chi2 = float(((o - e) ** 2 / e).sum())
        v = float(np.sqrt(chi2 / (o.sum() * (min(o.shape) - 1))))
        assoc[d] = round(v, 3)
        for a in sorted(ann[d].unique()):
            m = ann[d] == a
            rows.append({"dialect": d, "annotator": int(a), "serials": int(m.sum()),
                         **{f"{s}_serials": int((m & (tab["split"] == s)).sum()) for s in ("train", "dev", "test")},
                         "categories": int(tab.loc[m, "category"].nunique())})
    df = pd.DataFrame(rows)
    df.to_csv(out / "annotators.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        log.info("sentences per annotator\n%s", df.to_string(index=False))
    log.info("Cramer's V between annotator and category: %s", assoc)
    return {"per_annotator": rows, "cramers_v": assoc}


def train_texts(tab, serials):
    """Training texts in the order of step 06 (variety, script, serial), punctuation removed."""
    tr = tab.loc[sorted(serials)]
    texts, y, ser = [], [], []
    for v in s6.BANGLA:
        for script in ("bn", "rom"):
            texts += [s6.strip_punct(t) for t in tr[f"{v}:{script}"]]
            y += [s6.LABEL2ID[v]] * len(tr)
            ser += list(tr.index)
    return texts, y, ser


def fit_predict(texts, y, test_texts):
    import numpy as np
    fcfg = s6.FEATURES[SVM_FEATURES]
    feat = s6.TfidfFeatures(fcfg["char"], fcfg["word"])
    clf = s6.make_linear("svm", SVM_C, SVM_SEED).fit(feat.fit_transform(texts), y)
    return np.asarray(clf.decision_function(feat.transform(test_texts))).argmax(1)


def main() -> None:
    p = argparse.ArgumentParser(description="BUC step 17: annotator ablation of the SVM (CPU)")
    p.add_argument("--artifacts-dir", help="step 02 'outputs' folder (default: found under /kaggle/input)")
    p.add_argument("--output-dir", default="/kaggle/working/outputs")
    p.add_argument("--requirements", default=str(Path(__file__).resolve().with_name("requirements.txt")))
    p.add_argument("--dialects", default=",".join(ANNOTATOR_RULES), help="comma-separated dialect codes")
    p.add_argument("--bootstrap", type=int, default=10000, help="bootstrap resamples of test serials")
    p.add_argument("--diagnostic-only", action="store_true", help="annotator table and diagnostics only")
    p.add_argument("--no-install", action="store_true")
    p.add_argument("--quick", action="store_true", help="small sample, for testing the pipeline only")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S",
                        stream=sys.stdout)
    env = prepare_environment(args)
    if not args.artifacts_dir:
        hits = sorted(glob.glob("/kaggle/input/**/data/aligned.parquet", recursive=True))
        if not hits:
            raise SystemExit("step-02 output not found under /kaggle/input: attach the output of step02_prepare_data.py")
        if len(hits) > 1:
            raise SystemExit(f"several data/aligned.parquet found: {hits}; pass --artifacts-dir")
        args.artifacts_dir = str(Path(hits[0]).parents[1])
    import numpy as np
    import pandas as pd
    root = Path(args.artifacts_dir)
    out = Path(args.output_dir, "step17")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tab = pd.read_parquet(root / "data" / "aligned.parquet")
    serials = sorted(int(s) for s in tab.index)
    if not args.quick and serials != list(range(1, EXPECTED_N_SERIALS + 1)):
        raise SystemExit(f"serials are not 1..{EXPECTED_N_SERIALS} (found {len(serials)}, {serials[0]}..{serials[-1]})")
    ann = annotator_table(serials, serials[-1])
    diag = diagnostics(tab, ann, out)
    if args.diagnostic_only:
        (out / "diagnostics.json").write_text(json.dumps(diag, indent=1))
        return

    test = s6.load_eval(root, "test_full", False)
    train_serials = [s for s in serials if tab.at[s, "split"] == "train"]
    if args.quick:
        rng0 = np.random.default_rng(0)
        train_serials = sorted(rng0.choice(train_serials, size=min(300, len(train_serials)), replace=False).tolist())
        keep = set(rng0.choice(sorted({r["serial"] for r in test}), size=60, replace=False).tolist())
        test = [r for r in test if r["serial"] in keep]
    test_texts = [r["text_nopunct"] for r in test]
    t_label = np.array([s6.LABEL2ID[r["label"]] for r in test])
    t_script = np.array([r["script"] for r in test])
    t_serial = np.array([r["serial"] for r in test])
    t_var = np.array([r["label"] for r in test])
    log.info("training serials %d; test items %d (%d serials)", len(train_serials), len(test), len(set(t_serial)))

    texts, y, _ = train_texts(tab, train_serials)
    if not args.quick:
        ref_texts, ref_y, _ = s6.load_train(root, False)
        if ref_texts != texts or ref_y != y:
            raise SystemExit("training data differ from step 06")
    t1 = time.time()
    pred_full = fit_predict(texts, y, test_texts)
    fit_minutes = (time.time() - t1) / 60
    full = s6.metrics(np.eye(10)[pred_full], t_label, t_script, False)
    repro = {sc: {"macro_f1": full[sc]["macro_f1"], "target": REPRO_TARGET[sc],
                  "matches": abs(full[sc]["macro_f1"] - REPRO_TARGET[sc]) <= REPRO_TOL} for sc in ("bn", "rom")}
    log.info("full SVM: test macro-F1 bn %.3f (step 06: %.3f), rom %.3f (step 06: %.3f); one fit %.1f min",
             full["bn"]["macro_f1"], REPRO_TARGET["bn"], full["rom"]["macro_f1"], REPRO_TARGET["rom"], fit_minutes)
    if not args.quick and not all(r["matches"] for r in repro.values()):
        raise SystemExit("the full SVM does not reproduce step 06; check Python 3.12 and the package versions")

    dialects = [d.strip() for d in args.dialects.split(",") if d.strip()]
    folds = [(d, int(a)) for d in dialects for a in sorted(ann[d].unique())]
    n_sets = len({frozenset(s for s in train_serials if ann.at[s, d] == a) for d, a in folds})
    log.info("%d folds, %d distinct removal sets x 2 fits; estimated %.0f min", len(folds), n_sets,
             2 * n_sets * fit_minutes)
    rows, items, cache = [], [], {}
    for k, (d, a) in enumerate(folds):
        removed_u = frozenset(s for s in train_serials if ann.at[s, d] == a)
        if removed_u not in cache:
            seed = int(hashlib.sha256(",".join(map(str, sorted(removed_u))).encode()).hexdigest()[:8], 16)
            removed_c = frozenset(np.random.default_rng(seed).choice(train_serials, size=len(removed_u),
                                                                     replace=False).tolist())
            fits = {}
            for cond, removed in (("U", removed_u), ("C", removed_c)):
                tx, ty, _ = train_texts(tab, [s for s in train_serials if s not in removed])
                fits[cond] = fit_predict(tx, ty, test_texts)
            cache[removed_u] = (removed_c, fits)
        removed_c, preds = cache[removed_u]
        a_test = np.array([ann.at[s, d] == a for s in t_serial])
        target = (t_var == d) & a_test
        reference = (t_var == "std") & a_test
        for sc in ("bn", "rom"):
            r = {"dialect": d, "annotator": a, "script": sc, "train_serials_removed": len(removed_u),
                 "annotator_kept_in_C": len(removed_u - removed_c)}
            for name, m in (("target", target), ("reference", reference)):
                mm = m & (t_script == sc)
                for cond in ("C", "U"):
                    r[f"{name}_acc_{cond}"] = round(100 * float((preds[cond][mm] == t_label[mm]).mean()), 2)
                    items.append(pd.DataFrame({"fold": k, "dialect": d, "annotator": a, "script": sc, "type": name,
                                               "cond": cond, "serial": t_serial[mm],
                                               "correct": (preds[cond][mm] == t_label[mm]).astype(int)}))
                r[f"{name}_n"] = int(mm.sum())
            for cond in ("C", "U"):
                mf = s6.metrics(np.eye(10)[preds[cond]], t_label, t_script, False)
                r[f"macro_f1_{cond}"] = mf[sc]["macro_f1"]
            r["target_drop"] = round(r["target_acc_C"] - r["target_acc_U"], 2)
            r["reference_drop"] = round(r["reference_acc_C"] - r["reference_acc_U"], 2)
            r["did"] = round(r["target_drop"] - r["reference_drop"], 2)
            rows.append(r)
            log.info("[%d/%d] %s annotator %d %s: target recall C %.2f, U %.2f (drop %.2f); Standard drop %.2f; "
                     "effect %.2f", k + 1, len(folds), d, a, sc, r["target_acc_C"], r["target_acc_U"],
                     r["target_drop"], r["reference_drop"], r["did"])
        pd.DataFrame(rows).to_csv(out / "folds.csv", index=False)

    it = pd.concat(items, ignore_index=True)
    it.to_csv(out / "items.csv.gz", index=False)
    test_serials = np.array(sorted(set(t_serial)))
    pos = {s: i for i, s in enumerate(test_serials)}
    rng = np.random.default_rng(SVM_SEED)
    W = rng.multinomial(len(test_serials), np.full(len(test_serials), 1 / len(test_serials)), size=args.bootstrap)

    def per_serial(df):
        n, c = np.zeros(len(test_serials)), np.zeros(len(test_serials))
        np.add.at(n, df["serial"].map(pos).values, 1)
        np.add.at(c, df["serial"].map(pos).values, df["correct"].values)
        return n, c

    summary = []
    for sc in ("bn", "rom"):
        for d in dialects + ["all"]:
            sub = it[(it["script"] == sc) & ((it["dialect"] == d) if d != "all" else True)]
            point, boot = {}, {}
            for name in ("target", "reference"):
                for cond in ("C", "U"):
                    n, c = per_serial(sub[(sub["type"] == name) & (sub["cond"] == cond)])
                    point[(name, cond)] = 100 * c.sum() / n.sum()
                    boot[(name, cond)] = 100 * (W @ c) / (W @ n)
            drop = boot[("target", "C")] - boot[("target", "U")]
            ref = boot[("reference", "C")] - boot[("reference", "U")]
            did = drop - ref
            summary.append({
                "script": sc, "dialect": d,
                "target_recall_C": round(point[("target", "C")], 2), "target_recall_U": round(point[("target", "U")], 2),
                "target_drop": round(point[("target", "C")] - point[("target", "U")], 2),
                "target_drop_ci": [round(float(np.percentile(drop, q)), 2) for q in (2.5, 97.5)],
                "reference_drop": round(point[("reference", "C")] - point[("reference", "U")], 2),
                "did": round(point[("target", "C")] - point[("target", "U")]
                             - (point[("reference", "C")] - point[("reference", "U")]), 2),
                "did_ci": [round(float(np.percentile(did, q)), 2) for q in (2.5, 97.5)]})
    sm = pd.DataFrame(summary)
    sm.to_csv(out / "summary.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 100):
        log.info("STEP 17 SUMMARY (recall %%; C: annotator seen, U: annotator unseen; did: target drop minus "
                 "Standard drop)\n%s", sm.to_string(index=False))
    manifest = {"script": "step17_annotator_ablation.py",
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
                "finished_utc": datetime.now(timezone.utc).isoformat(), "hours": round((time.time() - t0) / 3600, 2),
                "annotator_rules": ANNOTATOR_RULES, "svm": {"features": SVM_FEATURES, "C": SVM_C, "seed": SVM_SEED},
                "reproduction": repro, "bootstrap": args.bootstrap, "diagnostics": diag, "environment": env,
                "args": vars(args), "cpu_count": os.cpu_count(), "quick": args.quick}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    (Path(args.output_dir) / "STEP17_DONE.txt").write_text(f"completed {datetime.now(timezone.utc).isoformat()}\n")


if __name__ == "__main__":
    main()

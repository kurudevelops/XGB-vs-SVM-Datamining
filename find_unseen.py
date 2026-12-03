#!/usr/bin/env python3
"""
Lists the photos in the data folder that were NOT used to train the models (no saved features), with the reason,
and can copy some of them into unseen/<pattern>/ for demo_compare.py.

Run after model_compare.py:   py find_unseen.py Data              (list only -> unseen_candidates.csv)
                              py find_unseen.py Data --copy        (also copy up to 2 per pattern into unseen/)
"""
import argparse
import re
import shutil
from pathlib import Path

import pandas as pd

EXTS = {".jpg", ".jpeg", ".png"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="folder with one sub-folder per pattern, e.g. Data")
    ap.add_argument("--copy", action="store_true", help="copy the listed photos into --out")
    ap.add_argument("--per-pattern", type=int, default=2, help="max photos copied per pattern")
    ap.add_argument("--out", default="unseen")
    a = ap.parse_args()

    cache = Path("models_out/features_88.pkl")
    if not cache.exists():
        raise SystemExit(f"Missing {cache}. Run model_compare.py first.")
    trained = set(pd.read_pickle(cache)["key"])

    flags = {}
    rep = Path("masks/mask_report.csv")
    if rep.exists():
        r = pd.read_csv(rep, dtype=str).fillna("")
        flags = {f"{p}/{s}": f for p, s, f in zip(r["pattern"], r["stem"], r["flag"])}

    rows = []
    for p in sorted(Path(a.data).rglob("*")):
        pat = p.parent.name
        if p.suffix.lower() not in EXTS or not re.fullmatch(r"[0-2]{3}", pat):
            continue
        key = f"{pat}/{p.stem}"
        if key in trained:
            continue
        reason = f"mask flagged: {flags[key]}" if flags.get(key) else "no mask (not processed or skipped)"
        rows.append({"pattern": pat, "file": p.name, "path": str(p), "reason": reason})

    df = pd.DataFrame(rows, columns=["pattern", "file", "path", "reason"])
    df.to_csv("unseen_candidates.csv", index=False)
    print(f"{len(trained)} photos were used in training; {len(df)} photos in {a.data}/ were not.")
    if len(df):
        print(df.groupby("pattern").size().rename("not_used").to_string())
    print("Full list: unseen_candidates.csv")

    if a.copy and len(df):
        picked = df.groupby("pattern").head(a.per_pattern)
        for r in picked.itertuples():
            dest = Path(a.out) / r.pattern / r.file
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(r.path, dest)
        print(f"Copied {len(picked)} photos into {a.out}/ (up to {a.per_pattern} per pattern).")


if __name__ == "__main__":
    main()
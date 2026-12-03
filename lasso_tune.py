#!/usr/bin/env python3
"""
Try looser lasso limits WITHOUT re-running the lasso: re-judges every photo in masks/mask_report.csv with the limits
you give, prints how many flagged photos would be accepted, and lists them (riskiest first) so you can check their
outlines in masks/_qc/ before re-running  py Backend/lasso.py auto  with the same limits.

Run from the repo root, e.g.:
    py lasso_tune.py --max-edge 0.15 --max-area 0.80 --max-bright 0.15
"""
import argparse

import pandas as pd

from Backend.lasso import judge

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--report", default="masks/mask_report.csv")
ap.add_argument("--min-area", type=float, default=0.04)
ap.add_argument("--max-area", type=float, default=0.65)
ap.add_argument("--max-edge", type=float, default=0.03)
ap.add_argument("--max-median-L", type=float, default=65.0)
ap.add_argument("--min-median-L", type=float, default=15.0)
ap.add_argument("--min-contrast", type=float, default=15.0)
ap.add_argument("--max-bright", type=float, default=0.05)
a = ap.parse_args()

rep = pd.read_csv(a.report, dtype={"pattern": str})
auto = rep[rep["source"] == "auto"].copy()
auto["new_flag"] = [judge(r, a) for r in auto.to_dict("records")]
was = auto["status"] == "flagged"
now = auto["new_flag"] != ""

print(f"{len(auto)} auto-masked photos: flagged before {was.sum()}, flagged with these limits {now.sum()}, "
      f"recovered {(was & ~now).sum()}")
print("\nStill flagged, by reason:")
print(auto.loc[now, "new_flag"].str.split("; ").explode().value_counts().to_string() if now.any() else "  none")
print("\nMeasured values of the photos flagged before (5th / 50th / 95th percentile):")
print(auto.loc[was, ["area", "edge_frac", "bright_frac", "contrast", "soil_L"]].quantile([0.05, 0.5, 0.95]).round(3).to_string())

rec = auto[was & ~now].sort_values(["edge_frac", "area", "bright_frac"], ascending=False)
rec["qc_image"] = "masks/_qc/" + rec["pattern"] + "_" + rec["stem"] + ".jpg"
rec[["pattern", "file", "flag", "area", "edge_frac", "bright_frac", "contrast", "qc_image"]].to_csv("lasso_recovered.csv", index=False)
print("\nRecovered photos -> lasso_recovered.csv (riskiest first). Open the first 20 qc_image files and check the outline "
      "is only around soil.")
print("Per pattern:", rec["pattern"].value_counts().sort_index().to_dict())

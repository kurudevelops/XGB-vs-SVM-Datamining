#!/usr/bin/env python3
"""
Single-image inference engine for SoilScan FastAPI backend.
Matched to the exact filenames inside Backend/.
"""
import base64
import io
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from skimage.color import rgb2lab

from lasso import auto_soil_hsv, make_iso_preview
from soil_common import (
    TARGET_WHITE,
    clean_reference,
    detect_mode,
    find_white,
    lin_to_srgb,
    load_srgb,
    set_scale,
    srgb_to_lin,
)
from soil_stack_common import extract_79_soil_features

LEVEL_MAP = {0: "L", 1: "M", 2: "H"}
LEVEL_NAME = {0: "Low", 1: "Medium", 2: "High"}


class SoilScanPredictor:
    def __init__(self, model_path="models_out/production_stack.joblib", max_side=800):
        self.max_side = max_side
        self.payload = joblib.load(model_path)

    def predict_image(self, image_path: str | Path, normalise_exposure: bool = False) -> dict:
        set_scale(self.max_side)
        rgb, _ = load_srgb(image_path, self.max_side)

        # 1. White Balance Standardization
        white = find_white(rgb)
        mode = detect_mode(rgb, white)
        is_container = mode == "container"
        ref_mask = clean_reference(rgb, white, is_container=is_container)

        lin = srgb_to_lin(rgb)
        ref = np.maximum(np.median(lin[ref_mask], axis=0), 1e-6)
        ref_lab = np.median(rgb2lab(rgb)[ref_mask], axis=0)

        flags = []
        if white.mean() < 0.10:
            flags.append("little white reference found")
        if np.hypot(ref_lab[1], ref_lab[2]) > 8:
            flags.append("white reference not neutral")

        gain = (TARGET_WHITE / ref) if normalise_exposure else (ref.mean() / ref)
        rgb_wb = lin_to_srgb(np.clip(lin * gain, 0, 1))

        # 2. HSV Lasso Mask
        set_scale(600)
        mask = auto_soil_hsv(rgb_wb)
        soil_ratio = float(mask.mean())
        if soil_ratio < 0.05 or soil_ratio > 0.85 or mask.sum() < 200:
            flags.append("implausible soil area")
            if mask.sum() < 200:
                return {
                    "status": "error",
                    "message": "Could not isolate soil. Ensure soil is placed on white paper/container.",
                    "qc_flags": flags,
                }

        # 3. Extract the 79 soil features (CIELAB colour + texture)
        lab = rgb2lab(rgb_wb)
        f79 = extract_79_soil_features(lab[mask], lab[..., 0], mask)
        X = f79[None, : self.payload["n_features"]]

        # 4. Predict N, P, K, each with its own winning model (SVM or XGBoost)
        results = {}
        pattern_digits = []
        for target in ["N", "P", "K"]:
            m = self.payload["models"][target]
            pred_idx = int(m["model"].predict(X)[0])
            proba = m["model"].predict_proba(X)[0]
            pattern_digits.append(str(pred_idx))
            results[target] = {
                "code": pred_idx,
                "level": LEVEL_MAP[pred_idx],
                "label": LEVEL_NAME[pred_idx],
                "model": m["name"],
                "confidence": round(float(proba[pred_idx]), 4),
            }

        iso_img = make_iso_preview(rgb_wb, mask)
        buf = io.BytesIO()
        iso_img.save(buf, format="JPEG", quality=85)
        iso_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        return {
            "status": "success",
            "pattern": "".join(pattern_digits),
            "mode_detected": mode,
            "qc_flags": flags,
            "results": results,
            "isolated_preview_base64": iso_b64,
        }
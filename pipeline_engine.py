"""Inference engine for Group 3's 12 models (A1-A4, B1-B4, C1-C4).

Loads lightweight bundles from ./models/ lazily with graceful fallbacks so
Streamlit starts quickly and runs sequential per-scope pipelines cleanly.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps


class ResidualBlock:  # Fallback placeholder replaced lazily if torch is available
    pass


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8", errors="ignore"))


def extract_student_params_regex(text: str) -> Dict[str, float]:
    """Extract human-stated learning metrics from Indonesian natural chat text."""
    low = text.lower()

    def _near(kws: List[str], default: float) -> float:
        for kw in kws:
            m1 = re.search(rf"(\d+(?:\.\d+)?)\s*(?:x|kali)?\s*(?:[a-z]+\s+){{0,2}}{kw}", low)
            if m1:
                return float(m1.group(1))
            m2 = re.search(rf"{kw}\s*(?:[a-z\-]+\s+){{0,3}}(?:sebanyak|=|:)?\s*(\d+(?:\.\d+)?)", low)
            if m2:
                return float(m2.group(1))
        return default

    video = _near(["video", "menonton", "nonton"], 20.0)
    latihan = _near(["latihan", "soal", "kuis"], 15.0)
    modul = _near(["modul", "bab", "berurutan"], 12.0)
    diskusi = _near(["diskusi", "forum", "bertanya"], 15.0)
    baca = _near(["membaca materi", "baca materi", "html", "baca"], 18.0)
    nilai = _near(["nilai", "niali", "skor", "ipk"], 70.0)
    nilai = max(0.0, min(100.0, nilai))
    return {
        "video": video,
        "latihan": latihan,
        "modul": modul,
        "diskusi": diskusi,
        "baca": baca,
        "nilai": nilai,
    }


class Group3PipelineEngine:
    """Sequential multi-model runner across Numeric (A1-A4), Image (B1-B4), Document (C1-C4)."""

    def __init__(self, models_dir: Path):
        self.models_dir = models_dir
        self._cache: Dict[str, Any] = {}

    def _find_file(self, *names: str) -> Optional[Path]:
        for name in names:
            p = self.models_dir / name
            if p.exists():
                return p
        return None

    def _load_joblib(self, key: str, *names: str) -> Any:
        if key not in self._cache:
            p = self._find_file(*names)
            if p:
                try:
                    self._cache[key] = joblib.load(p)
                except Exception as e:
                    self._cache[key] = None
                    self._cache[f"{key}_err"] = str(e)
            else:
                self._cache[key] = None
        return self._cache[key]

    def _load_cfg(self, slot: str) -> Dict[str, Any]:
        key = f"cfg_{slot}"
        if key not in self._cache:
            p = self._find_file(f"best_model_config_{slot}.json", f"best_model_config_{slot.lower()}.json")
            self._cache[key] = _load_json(p) if p else {}
        return self._cache[key]

    def _load_template_descriptions(self) -> Dict[str, str]:
        key = "b4_tpl_desc"
        if key not in self._cache:
            p = self._find_file("b4_template_descriptions.json")
            if p is None:
                alt = self.models_dir.parent / "b4_template_descriptions.json"
                p = alt if alt.exists() else None
            self._cache[key] = _load_json(p) if p else {}
        return self._cache[key]

    # --------------------------------------------------------
    # FITUR 1: PROFIL & RISIKO MAHASISWA (A4 -> A3 -> A1 & A2)
    # --------------------------------------------------------
    def run_student_pipeline(self, params: Dict[str, float], note: str = "") -> Dict[str, Any]:
        results: Dict[str, Any] = {"parsed_inputs": params, "steps": {}}

        # Step 1: A4 (KDD MOOC - PCA + K-Means K=4)
        a4_bundle = self._load_joblib("a4", "a4_best_model.joblib", "A4_best_model.joblib")
        if a4_bundle is not None:
            try:
                feat_map = {
                    "sequential_category_count": params["modul"],
                    "vertical_category_count": round(params["modul"] * 0.85, 2),
                    "problem_event_count": params["latihan"],
                    "discussion_category_count": params["diskusi"],
                    "html_category_count": params["baca"],
                    "video_event_count": params["video"],
                    "course_info_category_count": max(1.0, round(params["baca"] * 0.4, 2)),
                    "static_tab_category_count": max(1.0, round(params["baca"] * 0.3, 2)),
                    "chapter_category_count": max(1.0, round((params["video"] + params["baca"]) * 0.4, 2)),
                }
                feats = a4_bundle["features"]
                arr = np.array([[feat_map.get(c, 0.0) for c in feats]], dtype=np.float64)
                for idx, col in enumerate(feats):
                    lo, hi = a4_bundle["win_bounds"][col]
                    arr[0, idx] = np.clip(arr[0, idx], lo, hi)
                arr_log = np.log1p(np.maximum(0.0, arr))
                arr_sc = a4_bundle["scaler"].transform(arr_log)
                arr_pca = np.asarray(a4_bundle["pca"].transform(arr_sc), dtype=np.float64)
                cl_id = int(a4_bundle["model"].predict(arr_pca)[0])
                style_lbl = a4_bundle["cluster_label_map"].get(cl_id, f"Cluster {cl_id}")
                results["steps"]["A4"] = {"cluster": cl_id, "learning_style": style_lbl, "model": a4_bundle.get("best_method", "PCA + K-Means")}
            except Exception as e:
                results["steps"]["A4"] = {"note": f"A4 skipped: {e}"}
        else:
            results["steps"]["A4"] = {"learning_style": "Global (Simulasi)", "model": "a4_best_model.joblib belum dimuat"}

        # Step 2: A3 (EdNet-KT1 - Topic Profile)
        a3_bundle = self._load_joblib("a3", "A3_best_model.joblib", "a3_best_model.joblib")
        if a3_bundle is not None:
            try:
                topic_cols = a3_bundle.get("topic_cols", [])
                n_t = max(1, len(topic_cols))
                base_acc = params["nilai"] / 100.0
                vec = np.full((1, n_t), base_acc, dtype=np.float64)
                # Beri sedikit variasi sesuai keseimbangan latihan vs video
                if n_t >= 2:
                    vec[0, 0] = min(1.0, base_acc + (0.05 if params["latihan"] >= 20 else -0.08))
                sc_vec = np.asarray(a3_bundle["scaler"].transform(vec), dtype=np.float64)
                cl3 = int(a3_bundle["kmeans"].predict(sc_vec)[0])
                results["steps"]["A3"] = {
                    "profile_cluster": cl3,
                    "focus_note": "Siap pendalaman soal lanjutan" if params["nilai"] >= 75 else "Perlu penguatan konsep dasar & latihan soal",
                    "model": a3_bundle.get("best_method", "Repeated_LDA_KMeans"),
                }
            except Exception as e:
                results["steps"]["A3"] = {"note": f"A3 skipped: {e}"}

        # Step 3A: A1 (OULAD - Dropout & Pass/Fail)
        a1_model = self._load_joblib("a1", "A1_best_model.joblib", "a1_best_model.joblib")
        a1_cfg = self._load_cfg("A1")
        if a1_model is not None and a1_cfg.get("sample_input"):
            try:
                row_a1 = dict(a1_cfg["sample_input"])
                total_clicks = params["video"] * 8 + params["latihan"] * 6 + params["modul"] * 5 + params["diskusi"] * 4 + params["baca"] * 4
                for k in row_a1:
                    kl = k.lower()
                    if "click" in kl or "sum_click" in kl:
                        row_a1[k] = float(total_clicks)
                    elif "score" in kl or "tma" in kl or "mean_score" in kl or "assess" in kl:
                        row_a1[k] = float(params["nilai"])
                df_a1 = pd.DataFrame([row_a1])[a1_cfg["feature_columns"]]
                prob_drop1 = float(a1_model.predict_proba(df_a1)[:, 1][0])
                results["steps"]["A1"] = {
                    "dropout_probability": round(prob_drop1, 4),
                    "status": "Berisiko Tinggi Dropout" if prob_drop1 >= 0.5 else "Aman / Berpotensi Lulus",
                    "model": a1_cfg.get("best_model_name", "Modified_XGBoost"),
                }
            except Exception as e:
                results["steps"]["A1"] = {"note": f"A1 skipped: {e}"}

        # Step 3B: A2 (Students Dropout - Stacked Classifier)
        a2_bundle = self._load_joblib("a2", "A2_best_model.joblib", "a2_best_model.joblib")
        if a2_bundle is not None and isinstance(a2_bundle, dict) and "preprocessor" in a2_bundle:
            try:
                prep = a2_bundle["preprocessor"]
                row = dict(prep["default_values"])
                approx_grade = round((params["nilai"] / 100.0) * 20.0, 2)
                for col in prep["raw_feature_columns"]:
                    cl = col.lower()
                    if "grade" in cl:
                        row[col] = approx_grade
                    elif "approved" in cl:
                        row[col] = 5 if params["nilai"] >= 60 else 1
                    elif "evaluations" in cl:
                        row[col] = max(1, int(round(params["latihan"] / 3)))
                df_in = pd.DataFrame([row])
                for col in prep["categorical_cols"] + prep["binary_cols"]:
                    df_in[col] = df_in[col].astype(int)
                df_enc = pd.get_dummies(df_in, columns=prep["categorical_cols"], dtype=float)
                df_enc = df_enc.reindex(columns=prep["encoded_feature_columns"], fill_value=0.0)
                df_enc[prep["continuous_cols"]] = prep["scaler"].transform(df_enc[prep["continuous_cols"]])
                X_in = df_enc.values.astype(np.float32)
                probs = a2_bundle["model"].predict_proba(X_in)[0]
                cls_names = prep.get("class_names", ["Dropout", "Enrolled", "Graduate"])
                pred_cls = cls_names[int(np.argmax(probs))]
                results["steps"]["A2"] = {
                    "predicted_status": str(pred_cls),
                    "probabilities": {str(c): round(float(p), 4) for c, p in zip(cls_names, probs)},
                    "model": a2_bundle.get("model_name", "Stacked Classifier"),
                }
            except Exception as e:
                results["steps"]["A2"] = {"note": f"A2 skipped: {e}"}

        return results

    # --------------------------------------------------------
    # FITUR 2: PINDAI GAMBAR & TULISAN (B4 -> B3 -> B1 / B2)
    # --------------------------------------------------------
    def run_image_pipeline(self, pil_img: Image.Image, user_hint: str = "") -> Dict[str, Any]:
        hint_l = user_hint.lower()
        is_hw = any(
            k in hint_l
            for k in ["tulisan tangan", "tulisan", "huruf", "angka", "matematika", "rumus", "hitung", "persamaan", "coretan", "penulis", "simbol"]
        )
        is_doc = any(
            k in hint_l
            for k in ["faktur", "invoice", "dokumen", "tagihan", "nota", "kwitansi", "formulir", "tata letak", "layout", "kelompok"]
        )
        if is_hw and not is_doc:
            image_focus = "handwriting_math"
        elif is_doc and not is_hw:
            image_focus = "document_layout"
        else:
            image_focus = "auto"

        results: Dict[str, Any] = {"image_focus": image_focus, "steps": {}}

        # Step 1: B4 (FATURA DiT Base + K-Means K=50)
        b4_bundle = self._load_joblib("b4", "b4_best_model.joblib", "B4_best_model.joblib")
        if b4_bundle is not None and image_focus != "handwriting_math":
            try:
                import torch
                from transformers import AutoImageProcessor, BeitModel

                if "dit_proc" not in self._cache:
                    bid = b4_bundle.get("backbone_id", "microsoft/dit-base")
                    self._cache["dit_proc"] = AutoImageProcessor.from_pretrained(bid)
                    self._cache["dit_mdl"] = BeitModel.from_pretrained(bid, add_pooling_layer=False).eval()

                proc = self._cache["dit_proc"]
                mdl = self._cache["dit_mdl"]
                enc = proc(images=pil_img.convert("RGB"), return_tensors="pt")
                with torch.inference_mode():
                    vec = mdl(**enc).last_hidden_state.float().mean(dim=1).cpu().numpy()
                dists = np.linalg.norm(b4_bundle["centroids"] - vec, axis=1)
                best_k = int(np.argmin(dists))
                cluster_lbl = b4_bundle["cluster_label_map"].get(best_k, f"Cluster {best_k}")
                tpl_m = re.search(r"Template_\d+", cluster_lbl)
                tpl_id = tpl_m.group(0) if tpl_m else ""
                desc_map = self._load_template_descriptions()
                layout_desc = desc_map.get(tpl_id, "")
                min_dist = round(float(dists[best_k]), 3)
                if min_dist < 30:
                    sim_lvl = "Sangat cocok"
                elif min_dist <= 45:
                    sim_lvl = "Cukup mirip"
                else:
                    sim_lvl = "Pola agak berbeda dari arsip standar"

                results["steps"]["B4"] = {
                    "cluster_label": cluster_lbl,
                    "template_id": tpl_id,
                    "layout_description": layout_desc,
                    "similarity_level": sim_lvl,
                    "min_distance": min_dist,
                    "model": b4_bundle.get("best_method", "DiT Base + K-Means"),
                }
            except Exception as e:
                results["steps"]["B4"] = {"note": f"DiT belum dapat dimuat: {e}"}

        # Jika user jelas mengirim dokumen/faktur, cukup tampilkan analisis layout dokumen (B4)
        if image_focus == "document_layout":
            return results

        # Step 2: B3 (EMNIST SqueezeNet1_1_TL)
        b3_p = self._find_file("B3_best_model.pt", "b3_best_model.pt")
        if b3_p is not None:
            try:
                import torch
                import torch.nn as nn
                from torchvision.models import squeezenet1_1

                if "b3_mdl" not in self._cache:
                    ckpt = torch.load(b3_p, map_location="cpu", weights_only=False)
                    idx_map = ckpt["idx_to_char"]
                    sq = squeezenet1_1(weights=None)
                    sq.classifier[1] = nn.Conv2d(512, len(idx_map), kernel_size=1)
                    sq.load_state_dict(ckpt["state_dict"])
                    sq.eval()
                    self._cache["b3_mdl"] = (sq, ckpt)

                sq, ckpt = self._cache["b3_mdl"]
                sz = int(ckpt.get("sz", 64))
                im_b3 = pil_img.convert("RGB" if ckpt.get("rgb", True) else "L").resize((sz, sz))
                arr = np.asarray(im_b3, dtype=np.float32) / 255.0
                if arr.ndim == 2:
                    t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
                else:
                    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
                with torch.inference_mode():
                    probs = torch.softmax(sq(t), dim=-1)[0]
                    top_i = int(torch.argmax(probs).item())
                char_lbl = ckpt["idx_to_char"].get(top_i, ckpt["idx_to_char"].get(str(top_i), str(top_i)))
                results["steps"]["B3"] = {
                    "predicted_char": str(char_lbl),
                    "confidence": round(float(probs[top_i].item()), 4),
                    "model": ckpt.get("arch", "SqueezeNet1_1_TL"),
                }
            except Exception as e:
                results["steps"]["B3"] = {"note": f"B3 skipped: {e}"}

        # Step 3A: B1 (FragNet64 Writer ID - Pure PyTorch state_dict)
        b1_p = self._find_file("B1_best_model.pt", "b1_best_model.pt")
        b1_cfg = self._load_cfg("B1")
        if b1_p is not None and b1_cfg:
            try:
                import torch
                import torch.nn as nn
                import torch.nn.functional as F

                if "b1_mdl" not in self._cache:
                    def _cbr(in_ch, out_ch):
                        return nn.Sequential(
                            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                            nn.BatchNorm2d(out_ch),
                            nn.ReLU(inplace=True),
                            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                            nn.BatchNorm2d(out_ch),
                            nn.ReLU(inplace=True),
                        )

                    class _FragNet64(nn.Module):
                        def __init__(self, num_classes: int):
                            super().__init__()
                            self.pyr1 = _cbr(1, 64)
                            self.pyr2 = nn.Sequential(nn.MaxPool2d(2, 2), _cbr(64, 128))
                            self.pyr3 = nn.Sequential(nn.MaxPool2d(2, 2), _cbr(128, 256))
                            self.pyr4 = nn.Sequential(nn.MaxPool2d(2, 2), _cbr(256, 512))
                            self.frag1 = _cbr(1, 64)
                            self.frag2 = nn.Sequential(_cbr(128, 128), nn.MaxPool2d(2, 2))
                            self.frag3 = nn.Sequential(_cbr(256, 256), nn.MaxPool2d(2, 2))
                            self.frag4 = nn.Sequential(_cbr(512, 512), nn.MaxPool2d(2, 2))
                            self.frag_tail = nn.Sequential(_cbr(1024, 512), nn.MaxPool2d(2, 2))
                            self.classifier = nn.Linear(512, num_classes)
                            self.x_positions = [0, 16, 32, 48, 64]

                        def forward(self, x):
                            bsz = x.size(0)
                            g1 = self.pyr1(x)
                            g2 = self.pyr2(g1)
                            g3 = self.pyr3(g2)
                            g4 = self.pyr4(g3)
                            a0 = torch.cat([x[:, :, :, px : px + 64] for px in self.x_positions], dim=0)
                            a1 = torch.cat([g1[:, :, :, px : px + 64] for px in self.x_positions], dim=0)
                            a2 = torch.cat([g2[:, :, :, px // 2 : px // 2 + 32] for px in self.x_positions], dim=0)
                            a3 = torch.cat([g3[:, :, :, px // 4 : px // 4 + 16] for px in self.x_positions], dim=0)
                            a4 = torch.cat([g4[:, :, :, px // 8 : px // 8 + 8] for px in self.x_positions], dim=0)
                            f1 = torch.cat([self.frag1(a0), a1], dim=1)
                            f2 = torch.cat([self.frag2(f1), a2], dim=1)
                            f3 = torch.cat([self.frag3(f2), a3], dim=1)
                            f4 = torch.cat([self.frag4(f3), a4], dim=1)
                            feat = F.adaptive_avg_pool2d(self.frag_tail(f4), 1).flatten(1)
                            logits = self.classifier(feat).view(len(self.x_positions), bsz, -1).permute(1, 0, 2)
                            return F.softmax(logits, dim=-1).mean(dim=1)

                    ckpt = torch.load(b1_p, map_location="cpu", weights_only=False)
                    if isinstance(ckpt, dict) and "state_dict" in ckpt:
                        mdl_b1 = _FragNet64(num_classes=int(ckpt.get("num_classes", len(b1_cfg.get("idx_to_writer", {})))))
                        mdl_b1.load_state_dict(ckpt["state_dict"])
                        mdl_b1.eval()
                    elif hasattr(ckpt, "eval"):
                        mdl_b1 = ckpt.eval()
                    else:
                        mdl_b1 = torch.jit.load(b1_p, map_location="cpu").eval()
                    self._cache["b1_mdl"] = mdl_b1
                mdl_b1 = self._cache["b1_mdl"]
                prep = b1_cfg["preprocessing"]
                im_l = pil_img.convert(prep.get("color_mode", "L"))
                ow, oh = im_l.size
                th, tw = int(prep["target_height"]), int(prep["target_width"])
                sc = min(tw / max(ow, 1), th / max(oh, 1))
                im_res = im_l.resize((max(1, int(round(ow * sc))), max(1, int(round(oh * sc)))), Image.BILINEAR)
                canvas = Image.new("L", (tw, th), color=int(prep.get("pad_value", 255)))
                canvas.paste(im_res, ((tw - im_res.size[0]) // 2, (th - im_res.size[1]) // 2))
                x = torch.from_numpy(np.asarray(canvas, dtype=np.float32) / float(prep.get("normalize_div", 255.0))).unsqueeze(0).unsqueeze(0)
                with torch.inference_mode():
                    out = mdl_b1(x)
                    probs = out[0] if out.max() <= 1.0 and out.min() >= 0.0 else torch.softmax(out, dim=-1)[0]
                    top_i = int(torch.argmax(probs).item())
                writer = b1_cfg["idx_to_writer"].get(str(top_i), f"Writer_{top_i}")
                results["steps"]["B1"] = {
                    "predicted_writer": str(writer),
                    "confidence": round(float(probs[top_i].item()), 4),
                    "model": b1_cfg.get("best_model_name", "Repeated_FragNet64"),
                }
            except Exception as e:
                results["steps"]["B1"] = {"note": f"B1 skipped: {e}"}

        # Step 3B: B2 (Handwritten Math Symbol ResNet18) - aktif terutama untuk rumus/simbol
        b2_p = self._find_file("B2_best_model.pt", "b2_best_model.pt")
        b2_cfg = self._load_cfg("B2")
        if b2_p is not None and (b2_cfg or "rumus" in hint_l or "matematika" in hint_l or "hitung" in hint_l):
            try:
                import torch
                import torch.nn as nn

                class _ResBlock(nn.Module):
                    def __init__(self, in_ch, out_ch, stride=1):
                        super().__init__()
                        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
                        self.bn1 = nn.BatchNorm2d(out_ch)
                        self.relu = nn.ReLU(inplace=True)
                        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
                        self.bn2 = nn.BatchNorm2d(out_ch)
                        self.shortcut = nn.Sequential()
                        if stride != 1 or in_ch != out_ch:
                            self.shortcut = nn.Sequential(
                                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                                nn.BatchNorm2d(out_ch),
                            )

                    def forward(self, x):
                        out = self.relu(self.bn1(self.conv1(x)))
                        out = self.bn2(self.conv2(out))
                        return self.relu(out + self.shortcut(x))

                class _AdaptedResNet18(nn.Module):
                    def __init__(self, num_classes=22):
                        super().__init__()
                        self.stem = nn.Sequential(
                            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False),
                            nn.BatchNorm2d(32),
                            nn.ReLU(inplace=True),
                        )
                        self.layer1 = self._mk(32, 32, 2, 1)
                        self.layer2 = self._mk(32, 64, 2, 2)
                        self.layer3 = self._mk(64, 128, 2, 2)
                        self.layer4 = self._mk(128, 256, 2, 2)
                        self.pool = nn.AdaptiveAvgPool2d((1, 1))
                        self.fc = nn.Linear(256, num_classes)

                    def _mk(self, ic, oc, blk, st):
                        layers = [_ResBlock(ic, oc, stride=st)]
                        for _ in range(1, blk):
                            layers.append(_ResBlock(oc, oc, stride=1))
                        return nn.Sequential(*layers)

                    def forward(self, x):
                        x = self.stem(x)
                        x = self.layer1(x); x = self.layer2(x)
                        x = self.layer3(x); x = self.layer4(x)
                        return self.fc(torch.flatten(self.pool(x), 1))

                if "b2_mdl" not in self._cache:
                    ckpt = torch.load(b2_p, map_location="cpu", weights_only=False)
                    mdl_b2 = _AdaptedResNet18(num_classes=len(ckpt["classes"]))
                    mdl_b2.load_state_dict(ckpt["state_dict"])
                    mdl_b2.eval()
                    self._cache["b2_mdl"] = (mdl_b2, ckpt)

                mdl_b2, ckpt = self._cache["b2_mdl"]
                im_g = ImageOps.invert(pil_img.convert("L"))
                im_48 = im_g.resize((int(ckpt.get("img_size", 48)), int(ckpt.get("img_size", 48))))
                x = torch.from_numpy(np.asarray(im_48, dtype=np.float32) / 255.0).unsqueeze(0).unsqueeze(0)
                with torch.inference_mode():
                    probs = torch.softmax(mdl_b2(x), dim=-1)[0]
                    top_i = int(torch.argmax(probs).item())
                results["steps"]["B2"] = {
                    "predicted_symbol": str(ckpt["classes"][top_i]),
                    "confidence": round(float(probs[top_i].item()), 4),
                    "model": b2_cfg.get("best_method", "Modified_ResNet18"),
                }
            except Exception as e:
                results["steps"]["B2"] = {"note": f"B2 skipped: {e}"}

        return results

    # --------------------------------------------------------
    # FITUR 3: EVALUASI PAPER & REVIEW (C4 & C3 -> C2 -> C1)
    # --------------------------------------------------------
    def run_document_pipeline(self, doc_text: str) -> Dict[str, Any]:
        results: Dict[str, Any] = {"steps": {}}
        clean = " ".join(re.findall(r"[a-zA-Z]{3,}", doc_text.lower()))

        # Step 1A: C4 (ACL Anthology CFDTM TF-IDF Centroids)
        c4_bundle = self._load_joblib("c4", "c4_best_model.joblib", "C4_best_model.joblib")
        if c4_bundle is not None:
            try:
                vec = c4_bundle["tfidf_vectorizer"].transform([clean]).toarray()[0]
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
                sims = c4_bundle["topic_centroids"] @ vec
                top_t = int(np.argmax(sims))
                kw_map = c4_bundle.get("topic_keywords_map", {})
                raw_kw = kw_map.get(top_t) or kw_map.get(str(top_t)) or []
                if isinstance(raw_kw, str):
                    kw = [w.strip() for w in re.split(r"[,;|]+|\s+", raw_kw) if w.strip()][:8]
                else:
                    kw = list(raw_kw)[:8]
                results["steps"]["C4"] = {
                    "topic_id": top_t,
                    "keywords": kw,
                    "similarity": round(float(sims[top_t]), 4),
                    "model": c4_bundle.get("best_method", "CFDTM Resmi K=50"),
                }
            except Exception as e:
                results["steps"]["C4"] = {"note": f"C4 skipped: {e}"}

        # Step 1B: C3 (NIPS Concentrated Topic ETM)
        c3_bundle = self._load_joblib("c3", "C3_best_model.joblib", "c3_best_model.joblib")
        if c3_bundle is not None:
            try:
                dictionary = c3_bundle["dictionary"]
                bow = dictionary.doc2bow(clean.split())
                if bow:
                    import torch

                    v_size = int(c3_bundle["V"])
                    x_bow = np.zeros((1, v_size), dtype=np.float32)
                    for wid, cnt in bow:
                        if wid < v_size:
                            x_bow[0, wid] = float(cnt)
                    eta = c3_bundle["eta_cdtm"]
                    if hasattr(eta, "shape") and eta.shape[1] == v_size:
                        scores = eta @ x_bow[0]
                        top_k3 = int(np.argmax(scores))
                        top_w_idx = np.argsort(-eta[top_k3])[:6]
                        kw3 = [dictionary[int(i)] for i in top_w_idx if int(i) in dictionary]
                        results["steps"]["C3"] = {
                            "nips_topic_id": top_k3,
                            "keywords": kw3,
                            "model": c3_bundle.get("best_method", "Modified_ETM"),
                        }
            except Exception as e:
                results["steps"]["C3"] = {"note": f"C3 skipped: {e}"}

        # Step 2: C2 (PeerRead Acceptance Prediction)
        c2_model = self._load_joblib("c2", "C2_best_model.joblib", "c2_best_model.joblib")
        c2_cfg = self._load_cfg("C2")
        if c2_model is not None and c2_cfg.get("coarse_columns"):
            try:
                low = doc_text.lower()
                words = doc_text.split()
                row_c2: Dict[str, Any] = {
                    "abstract_contains_deep": int("deep" in low),
                    "abstract_contains_neural": int("neural" in low),
                    "abstract_contains_embedding": int("embedding" in low),
                    "abstract_contains_outperform": int("outperform" in low),
                    "abstract_contains_novel": int("novel" in low),
                    "abstract_contains_state_of_the_art": int("state-of-the-art" in low or "state of the art" in low),
                    "title_length": min(25, max(4, len(words) // 12)),
                    "num_authors": 3,
                    "most_recent_refs_year": 2024,
                    "num_refs": max(10, low.count("[") + 15),
                    "num_refmentions": 25,
                    "avg_length_refs_mention": 110.0,
                    "num_recent_refs": 12,
                    "num_ref_to_figures": 3,
                    "num_ref_to_tables": 3,
                    "num_ref_to_sections": 5,
                    "num_ref_to_equations": 4,
                    "num_ref_to_theorems": 0,
                    "num_uniq_words": max(50, len(set(words))),
                    "num_sections": 6,
                    "avg_sentence_length": round(len(words) / max(1, doc_text.count(".")), 1),
                    "contains_appendix": int("appendix" in low),
                    "prop_of_freq_words": 0.25,
                    "abstract": doc_text,
                }
                for col in c2_cfg.get("feature_columns", []):
                    row_c2.setdefault(col, 0)
                df_c2 = pd.DataFrame([row_c2])[c2_cfg["feature_columns"]]
                prob_acc = float(c2_model.predict_proba(df_c2)[:, 1][0])
                results["steps"]["C2"] = {
                    "accept_probability": round(prob_acc, 4),
                    "prediction": "Potensi Diterima (Accept)" if prob_acc >= 0.5 else "Perlu Penguatan / Revisi",
                    "model": c2_cfg.get("best_method", "Modified_RandomForest_TFIDF_SVD"),
                }
            except Exception as e:
                results["steps"]["C2"] = {"note": f"C2 skipped: {e}"}

        # Step 3: C1 (ICLR Politeness & Review Acceptance Signal - Pure PyTorch state_dict)
        c1_p = self._find_file("C1_best_model.pt", "c1_best_model.pt")
        c1_cfg = self._load_cfg("C1")
        if c1_p is not None and c1_cfg.get("word2idx"):
            try:
                import torch
                import torch.nn as nn
                import torch.nn.functional as F

                if "c1_mdl" not in self._cache:
                    class _TextCNN(nn.Module):
                        def __init__(self, vocab_size: int, embed_dim: int = 300, num_filters: int = 50, kernel_sizes=(3, 4, 5)):
                            super().__init__()
                            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
                            self.convs = nn.ModuleList([nn.Conv1d(embed_dim, num_filters, kernel_size=k) for k in kernel_sizes])
                            self.dropout = nn.Dropout(0.3)
                            self.fc = nn.Linear(num_filters * len(kernel_sizes), 2)

                        def forward(self, x):
                            emb = self.embedding(x).permute(0, 2, 1)
                            pooled = [F.relu(conv(emb)).max(dim=2).values for conv in self.convs]
                            return self.fc(self.dropout(torch.cat(pooled, dim=1)))

                    ckpt = torch.load(c1_p, map_location="cpu", weights_only=False)
                    if isinstance(ckpt, dict) and "state_dict" in ckpt:
                        mdl_c1 = _TextCNN(
                            vocab_size=int(ckpt.get("vocab_size", 20000)),
                            embed_dim=int(ckpt.get("embed_dim", 300)),
                            num_filters=int(ckpt.get("num_filters", 50)),
                            kernel_sizes=tuple(ckpt.get("kernel_sizes", [3, 4, 5])),
                        )
                        mdl_c1.load_state_dict(ckpt["state_dict"])
                        mdl_c1.eval()
                    elif hasattr(ckpt, "eval"):
                        mdl_c1 = ckpt.eval()
                    else:
                        mdl_c1 = torch.jit.load(c1_p, map_location="cpu").eval()
                    self._cache["c1_mdl"] = mdl_c1
                mdl_c1 = self._cache["c1_mdl"]
                vocab = c1_cfg["word2idx"]
                max_len = int(c1_cfg.get("max_len", 256))
                toks = re.findall(r"[a-z0-9']+", doc_text.lower())[:max_len]
                ids = [vocab.get(t, 1) for t in toks]
                ids += [0] * max(0, max_len - len(ids))
                x_t = torch.tensor([ids], dtype=torch.long)
                with torch.inference_mode():
                    probs = F.softmax(mdl_c1(x_t), dim=-1)[0]
                p_acc = float(probs[1].item())
                results["steps"]["C1"] = {
                    "review_accept_signal": round(p_acc, 4),
                    "tone_signal": "Konstruktif / Mengarah Diterima" if p_acc >= 0.5 else "Sopan tetapi Berpotensi Kritis / Ditolak",
                    "model": c1_cfg.get("best_model_name", "Repeated_TextCNN"),
                }
            except Exception as e:
                results["steps"]["C1"] = {"note": f"C1 skipped: {e}"}

        return results

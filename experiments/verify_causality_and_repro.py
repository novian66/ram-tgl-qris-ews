#!/usr/bin/env python3
"""
experiments/verify_causality_and_repro.py
Automated verification module for:
  1. Temporal causality & zero train/val/test leakage (thread, campaign, and time boundaries)
  2. Privacy & UU PDP No. 27/2022 PII sanitization compliance across A1, A4, A4_Relations, A5
  3. Reference metric reproduction consistency against published manuscript tables
"""

import os
import re
import sys
import json
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "real_annotated")
RES_DIR = os.path.join(BASE_DIR, "results", "real_v1")


def check_causality_and_splits():
    print("[1/3] Checking chronological splits and zero cross-split leakage...")
    a1 = pd.read_csv(os.path.join(DATA_DIR, "A1_Real_Social_Posts.csv"))
    a3 = pd.read_csv(os.path.join(DATA_DIR, "A3_Real_Post_Annotations.csv"))
    a5 = pd.read_csv(os.path.join(DATA_DIR, "A5_Real_Labels_and_Splits_EVAL_ONLY.csv"))
    df = a1.merge(a3[["post_id", "campaign_cluster_hint"]], on="post_id").merge(a5, on="post_id")

    assert len(df) == 1517, f"Expected 1517 posts, got {len(df)}"
    df["pub_dt"] = pd.to_datetime(df["published_at"], utc=True)

    # 1a. Strict chronological split boundaries
    tr_max = df.loc[df["split"] == "train", "pub_dt"].max()
    va_min = df.loc[df["split"] == "val", "pub_dt"].min()
    va_max = df.loc[df["split"] == "val", "pub_dt"].max()
    te_min = df.loc[df["split"] == "test", "pub_dt"].min()
    assert tr_max < va_min, f"Temporal overlap train/val: {tr_max} >= {va_min}"
    assert va_max < te_min, f"Temporal overlap val/test: {va_max} >= {te_min}"

    # 1b. Zero thread/group/campaign overlap across splits
    splits = ["train", "val", "test"]
    for col in ["thread_root_url", "group_key", "campaign_cluster_hint"]:
        sets = {
            s: set(df.loc[df["split"] == s, col].dropna().astype(str).str.strip()) - {""}
            for s in splits
        }
        for i in range(len(splits)):
            for j in range(i + 1, len(splits)):
                s1, s2 = splits[i], splits[j]
                ov = sets[s1].intersection(sets[s2])
                assert len(ov) == 0, f"Leakage on {col} between {s1} and {s2}: {ov}"

    tr_wib = tr_max.tz_convert("Asia/Jakarta").date()
    va_min_wib = va_min.tz_convert("Asia/Jakarta").date()
    va_max_wib = va_max.tz_convert("Asia/Jakarta").date()
    te_wib = te_min.tz_convert("Asia/Jakarta").date()
    print(f"      PASS: Strict chronological order WIB ({tr_wib} < {va_min_wib}..{va_max_wib} < {te_wib})")
    print("      PASS: Zero thread_root_url, group_key, and campaign_cluster_hint overlap across splits.")


def check_privacy_sanitization():
    print("[2/3] Auditing PII sanitization compliance (UU PDP No. 27/2022)...")
    a1 = pd.read_csv(os.path.join(DATA_DIR, "A1_Real_Social_Posts.csv"))
    a4 = pd.read_csv(os.path.join(DATA_DIR, "A4_Real_Post_Metadata.csv"))
    a4r = pd.read_csv(os.path.join(DATA_DIR, "A4_Real_Relations.csv"))
    a5 = pd.read_csv(os.path.join(DATA_DIR, "A5_Real_Labels_and_Splits_EVAL_ONLY.csv"))

    # Verify author_id hashed
    assert a1["author_id"].str.startswith("AUTH_").all(), "Found non-hashed author_id in A1"
    # Verify zero raw http URLs in social tables (A1, A4, A4_Relations, A5)
    for name, series in [
        ("A1.url", a1["url"]),
        ("A1.thread_root_url", a1["thread_root_url"]),
        ("A1.text", a1["text"]),
        ("A4.thread_root_url", a4["thread_root_url"]),
        ("A4_Relations.src", a4r["src"]),
        ("A4_Relations.dst", a4r["dst"]),
        ("A5.group_key", a5["group_key"]),
    ]:
        n_http = series.fillna("").astype(str).str.contains(r"https?://", case=False).sum()
        assert n_http == 0, f"Found {n_http} raw URLs in {name}"

    # Verify zero @mentions, emails, phone numbers, or 9+ digit personal IDs in A1.text
    texts = a1["text"].fillna("").astype(str)
    checks = {
        "@mentions": r"@[A-Za-z0-9_.]+",
        "emails": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
        "phone_numbers": r"(?:\+?62[\s-]?8|\+?62[\s-]?21|\b08)\d(?:[\s-]?\d){6,12}",
        "long_numeric_ids_9plus": r"\b\d{9,}\b",
    }
    for label, pat in checks.items():
        cnt = texts.str.contains(pat, regex=True).sum()
        assert cnt == 0, f"Found {cnt} unredacted {label} in A1.text"

    # Verify merchant_id and qr_ref_observed pseudonymized consistently
    mer_vals = a4["merchant_id"].dropna().astype(str)
    mer_vals = mer_vals[mer_vals != ""]
    assert mer_vals.str.startswith("merchant:MERCH_").all(), "Found non-pseudonymized merchant_id in A4"
    qr_vals = a4["qr_ref_observed"].dropna().astype(str)
    qr_vals = qr_vals[qr_vals != ""]
    assert qr_vals.str.startswith("qris_ref:QR_").all(), "Found non-pseudonymized qr_ref_observed in A4"

    print("      PASS: 0 raw social URLs, 0 @mentions, 0 emails, 0 phone numbers, 0 NIK/account IDs.")
    print("      PASS: All author_id, url, thread_root_url, merchant_id, and qr_ref_observed pseudonymized.")


def check_reproduced_metrics():
    print("[3/3] Verifying reproduced results against manuscript reference metrics...")
    c3_path = os.path.join(RES_DIR, "Real_C3_Cluster_Baseline_Comparison.csv")
    b5_path = os.path.join(RES_DIR, "Real_B5_Post_Ablation_5seed.csv")
    st_path = os.path.join(RES_DIR, "Real_C3_Robustness_Stress.csv")
    lt_path = os.path.join(RES_DIR, "Real_LeadTime_Jagakarsa_CaseStudy.json")
    gs_path = os.path.join(RES_DIR, "Real_Graph_Stats.json")

    for p in [c3_path, b5_path, st_path, lt_path, gs_path]:
        assert os.path.exists(p), f"Missing result artifact: {p} (run reproduce_all.sh first)"

    df_c3 = pd.read_csv(c3_path).set_index("model")
    df_b5 = pd.read_csv(b5_path).set_index("model")
    df_st = pd.read_csv(st_path)
    with open(lt_path) as f:
        lt = json.load(f)
    with open(gs_path) as f:
        gs = json.load(f)

    # Check graph statistics (Table 2)
    assert gs["total_entity_nodes"] == 3424, f"Entity nodes mismatch: {gs['total_entity_nodes']}"
    assert gs["b3_causal_post_edges"] == 4283, f"Causal edges mismatch: {gs['b3_causal_post_edges']}"

    # Check empirical lead time (+23.2h)
    assert abs(lt["empirical_lead_time_hours"] - 23.2) <= 0.1, f"Lead time mismatch: {lt['empirical_lead_time_hours']}"

    # Check key C1 metrics (Table 5 — UU PDP sanitized corpus) within tight tolerance
    c1 = df_c3.loc["C1_proposed"]
    print(f"      C1 Cluster Test: PR-AUC={c1['pr_auc']:.4f}, F1={c1['f1']:.4f}, Prec={c1['precision']:.4f}, "
          f"Rec={c1['recall']:.4f}, Brier={c1['brier']:.4f}, ECE={c1['ece']:.4f}, FA/wk={c1['false_alerts_per_week']:.2f}")
    assert abs(c1["pr_auc"] - 0.6288) <= 0.005, f"C1 PR-AUC drift: {c1['pr_auc']}"
    assert abs(c1["f1"] - 0.7059) <= 0.005, f"C1 F1 drift: {c1['f1']}"
    assert abs(c1["false_alerts_per_week"] - 0.73) <= 0.05, f"C1 FA/wk drift: {c1['false_alerts_per_week']}"

    # Check key F3 & F4 metrics (Table 4 — UU PDP sanitized corpus)
    f3 = df_b5.loc["F3_Reliab_Gated"]
    f4 = df_b5.loc["F4_Gated_Isotonic"]
    print(f"      F3 Post Test   : PR-AUC={f3['pr_auc_mean']:.4f}, F1={f3['f1_mean']:.4f}")
    print(f"      F4 Calibrated  : Brier={f4['brier_mean']:.4f}, ECE={f4['ece_mean']:.4f}")
    assert abs(f3["f1_mean"] - 0.6456) <= 0.010, f"F3 F1 drift: {f3['f1_mean']}"
    assert abs(f4["ece_mean"] - 0.0418) <= 0.010, f"F4 ECE drift: {f4['ece_mean']}"

    # Check 300% Repost Stress Test retention
    c1_rp = df_st[(df_st["scenario"] == "High_Repost_Rumor_300%") & (df_st["model"] == "C1_proposed")].iloc[0]
    assert abs(c1_rp["f1"] - c1["f1"]) < 1e-9, "C1 should have 0% degradation under 300% repost noise!"
    print(f"      Stress 300% RP : C1 F1={c1_rp['f1']:.4f}, FA/wk={c1_rp['false_alerts_per_week']:.2f} (0% degradation)")
    print("      PASS: All reproduced metrics match reference values.")


if __name__ == "__main__":
    check_causality_and_splits()
    check_privacy_sanitization()
    check_reproduced_metrics()
    print("\nALL CAUSALITY, PRIVACY, AND REPRODUCIBILITY CHECKS PASSED.")

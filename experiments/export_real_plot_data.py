#!/usr/bin/env python3
"""
experiments/export_real_plot_data.py
Menghasilkan artefak pelengkap nyata (tanpa angka fiktif) untuk grafik & tabel naskah Q1
dari dataset real 1.517 unggahan (data/real_annotated/):
  - results/real_v1/Real_Test_Cluster_Scores.csv     (139 klaster uji Des 2026 dengan skor C1 & M1)
  - results/real_v1/Real_Window_Sensitivity.csv      (sensitivitas W in {24, 48, 72, 96} jam pada test real)
  - results/real_v1/Real_Runtime_Benchmark.json      (latensi CPU aktual pada 1.517 unggahan real)
  - results/real_v1/Real_Graph_Stats.json            (jumlah node/edge tepat untuk Tabel 2)
"""

import os
import sys
import json
import time
import platform
import numpy as np
import pandas as pd
import networkx as nx
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, f1_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
from experiments.run_real_qris_pipeline import (
    clean_qris_text, best_f1_threshold, eval_binary,
    RealTemporalGraphEncoder, FusionClassifier, ClusterAttentionRiskModel,
    compute_b2_reliability, build_causal_post_edges, build_observable_clusters, SEEDS
)

DATA_DIR = os.path.join(BASE_DIR, "data", "real_annotated")
OUT_DIR = os.path.join(BASE_DIR, "results", "real_v1")


def build_windowed_clusters(df_sub, df_meta_sub, b2_map, window_hours=72):
    """Bangun klaster kausal dengan syarat selisih waktu antar-post <= window_hours."""
    G = nx.Graph()
    for pid in df_sub["post_id"]:
        G.add_node(pid)
    meta_idx = df_meta_sub.set_index("post_id").to_dict(orient="index")
    posts_idx = df_sub.set_index("post_id").to_dict(orient="index")

    groups = {}
    for pid in df_sub["post_id"]:
        m = meta_idx.get(pid, {})
        mer = str(m.get("merchant_id") or "").strip()
        qr = str(m.get("qr_ref_observed") or "").strip()
        th = str(posts_idx[pid].get("thread_root_url") or "").strip()
        if mer and mer != "nan":
            groups.setdefault(("mer", mer), []).append(pid)
        if qr and qr != "nan":
            groups.setdefault(("qr", qr), []).append(pid)
        if th and th != "nan":
            groups.setdefault(("th", th), []).append(pid)

    for _, plist in groups.items():
        plist_s = sorted(plist, key=lambda p: posts_idx[p]["dt"])
        for i in range(len(plist_s) - 1):
            p1, p2 = plist_s[i], plist_s[i + 1]
            dt_h = (posts_idx[p2]["dt"] - posts_idx[p1]["dt"]).total_seconds() / 3600.0
            if dt_h <= window_hours:
                G.add_edge(p1, p2)

    clusters = []
    for comp in sorted(nx.connected_components(G), key=lambda c: min(c)):
        pids = sorted(list(comp))
        all_auths = set(posts_idx[p]["author_id"] for p in pids)
        ind_auths = set(posts_idx[p]["author_id"] for p in pids if b2_map[p]["I"] > 0.0)
        labs = [posts_idx[p]["binary_label"] for p in pids if pd.notna(posts_idx[p]["binary_label"])]
        if not labs:
            continue
        y_c = 1 if any(int(l) == 1 for l in labs) else 0
        latest_dt = max(posts_idx[p]["dt"] for p in pids)
        plats = sorted(list(set(posts_idx[p]["platform"] for p in pids)))
        clusters.append({
            "cluster_id": f"CL_{pids[0]}",
            "post_ids": pids,
            "n_posts": len(pids),
            "n_total_authors": len(all_auths),
            "n_independent_sources": len(ind_auths),
            "mean_rel": float(np.mean([b2_map[p]["r"] for p in pids])),
            "max_ev": float(np.max([b2_map[p]["E"] for p in pids])),
            "label": y_c,
            "latest_dt": latest_dt.tz_convert("Asia/Jakarta").isoformat(),
            "platforms": "+".join(plats),
        })
    return clusters


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df_a1 = pd.read_csv(os.path.join(DATA_DIR, "A1_Real_Social_Posts.csv"), encoding="utf-8-sig")
    df_a3 = pd.read_csv(os.path.join(DATA_DIR, "A3_Real_Post_Annotations.csv"), encoding="utf-8-sig")
    df_a4 = pd.read_csv(os.path.join(DATA_DIR, "A4_Real_Post_Metadata.csv"), encoding="utf-8-sig")
    df_rel = pd.read_csv(os.path.join(DATA_DIR, "A4_Real_Relations.csv"), encoding="utf-8-sig")
    df_a5 = pd.read_csv(os.path.join(DATA_DIR, "A5_Real_Labels_and_Splits_EVAL_ONLY.csv"), encoding="utf-8-sig")

    # 1. Exact Graph Stats for Table 2
    n_posts = len(df_a1)
    n_auth = df_a1["author_id"].nunique()
    n_mer = df_a4["merchant_id"].dropna().replace("", np.nan).dropna().nunique()
    n_reg = df_a4["region_id"].dropna().replace("", np.nan).dropna().nunique()
    n_qr = df_a4["qr_ref_observed"].dropna().replace("", np.nan).dropna().nunique()
    n_threads = df_a1["thread_root_url"].dropna().nunique()
    graph_stats = {
        "n_posts": int(n_posts),
        "n_authors": int(n_auth),
        "n_merchants": int(n_mer),
        "n_regions": int(n_reg),
        "n_qris_refs": int(n_qr),
        "n_threads": int(n_threads),
        "total_entity_nodes": int(n_posts + n_auth + n_mer + n_reg + n_qr + n_threads),
        "total_hetero_relations": int(len(df_rel)),
        "platforms_total": df_a1["platform"].value_counts().to_dict(),
    }

    df = df_a1.merge(df_a5[["post_id", "split", "group_key", "binary_label"]], on="post_id")
    df["dt"] = pd.to_datetime(df["published_at"], format="mixed", utc=True)
    df.sort_values(by="dt", inplace=True)
    df.reset_index(drop=True, inplace=True)
    df["clean_text"] = df["text"].apply(clean_qris_text)
    pid2idx = {p: i for i, p in enumerate(df["post_id"])}

    idx_tr = np.where((df["split"] == "train") & df["binary_label"].notna())[0]
    idx_va = np.where((df["split"] == "val") & df["binary_label"].notna())[0]
    y_all = df["binary_label"].fillna(-1).astype(int).values
    y_tr, y_va = y_all[idx_tr], y_all[idx_va]

    tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=5000, min_df=2)
    X_tr = tfidf.fit_transform(df.loc[df["split"] == "train", "clean_text"])
    X_all = tfidf.transform(df["clean_text"])
    svd = TruncatedSVD(n_components=64, random_state=20261020).fit(X_tr)
    S_all = normalize(svd.transform(X_all), norm="l2").astype(np.float32)

    m1_lr = LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=20261020).fit(X_all[idx_tr], y_tr)
    m1_all_p = m1_lr.predict_proba(X_all)[:, 1]
    a5_map = {p: float(prob) for p, prob in zip(df["post_id"], m1_all_p)}

    b2_map = compute_b2_reliability(df_a1, df_a3, df_a4)
    R_vec_all = np.array([b2_map[p]["rel_vec"] for p in df["post_id"]], dtype=np.float32)
    M_vec_all = np.array([b2_map[p]["m"] for p in df["post_id"]], dtype=np.float32)
    R_sc_all = np.array([[b2_map[p]["r"]] for p in df["post_id"]], dtype=np.float32)
    e_src, e_dst, e_dt = build_causal_post_edges(df, df_a4)
    graph_stats["b3_causal_post_edges"] = int(e_src.numel())
    with open(os.path.join(OUT_DIR, "Real_Graph_Stats.json"), "w", encoding="utf-8") as f:
        json.dump(graph_stats, f, indent=2)

    S_t = torch.tensor(S_all, dtype=torch.float32)
    R_t = torch.tensor(R_vec_all, dtype=torch.float32)
    M_t = torch.tensor(M_vec_all, dtype=torch.float32)
    R_sc_t = torch.tensor(R_sc_all, dtype=torch.float32)
    y_t = torch.tensor(np.clip(y_all, 0, 1), dtype=torch.float32)
    pos_w = torch.tensor([np.sqrt((y_tr == 0).sum() / max(1, y_tr.sum()))], dtype=torch.float32)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    tr_nodes = set(np.where(df["split"] == "train")[0])
    tr_emask = torch.tensor([(int(s) in tr_nodes and int(d) in tr_nodes) for s, d in zip(e_src, e_dst)], dtype=torch.bool)
    tr_src, tr_dst, tr_dt = e_src[tr_emask], e_dst[tr_emask], e_dt[tr_emask]

    F3_embs, F3_probs = [], []
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        b4 = RealTemporalGraphEncoder(64, 16, 64, 0.02, 0.30)
        opt = optim.Adam(b4.parameters(), lr=0.004, weight_decay=2e-3)
        best_pr, best_st = -1.0, None
        for ep in range(70):
            b4.train(); opt.zero_grad()
            _, lg = b4(S_t, tr_src, tr_dst, tr_dt, node_rel=R_sc_t)
            crit(lg[idx_tr], y_t[idx_tr]).backward(); opt.step()
            if (ep + 1) % 5 == 0:
                b4.eval()
                with torch.no_grad():
                    _, vl = b4(S_t, e_src, e_dst, e_dt, node_rel=R_sc_t)
                    vpr = average_precision_score(y_va, torch.sigmoid(vl[idx_va]).numpy())
                    if vpr >= best_pr: best_pr, best_st = vpr, {k: v.clone() for k, v in b4.state_dict().items()}
        b4.load_state_dict(best_st); b4.eval()
        with torch.no_grad():
            H_t, _ = b4(S_t, e_src, e_dst, e_dt, node_rel=R_sc_t)
            H_t = H_t.detach()

        torch.manual_seed(seed)
        f3 = FusionClassifier("F3", 64, 64, 6, 64, 0.30)
        opt_f = optim.Adam(f3.parameters(), lr=0.003, weight_decay=2e-3)
        best_pr, best_st = -1.0, None
        for ep in range(80):
            f3.train(); opt_f.zero_grad()
            _, fl = f3(S_t[idx_tr], H_t[idx_tr], R_t[idx_tr], M_t[idx_tr])
            crit(fl, y_t[idx_tr]).backward(); opt_f.step()
            if (ep + 1) % 5 == 0:
                f3.eval()
                with torch.no_grad():
                    _, vl = f3(S_t[idx_va], H_t[idx_va], R_t[idx_va], M_t[idx_va])
                    vpr = average_precision_score(y_va, torch.sigmoid(vl).numpy())
                    if vpr >= best_pr: best_pr, best_st = vpr, {k: v.clone() for k, v in f3.state_dict().items()}
        f3.load_state_dict(best_st); f3.eval()
        with torch.no_grad():
            e_all, l_all = f3(S_t, H_t, R_t, M_t)
            F3_embs.append(e_all.numpy())
            F3_probs.append(torch.sigmoid(l_all).numpy())

    F3_t = torch.tensor(np.mean(F3_embs, axis=0), dtype=torch.float32)
    F3_p_t = torch.tensor(np.mean(F3_probs, axis=0)[:, None], dtype=torch.float32)

    tr_cl = build_observable_clusters(df[df["split"] == "train"], df_a4, b2_map)
    va_cl = build_observable_clusters(df[df["split"] == "val"], df_a4, b2_map)
    te_cl_w = build_windowed_clusters(df[df["split"] == "test"], df_a4, b2_map, window_hours=99999)
    y_tr_c = np.array([c["label"] for c in tr_cl])
    y_va_c = np.array([c["label"] for c in va_cl])
    c_crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([np.sqrt((y_tr_c == 0).sum() / max(1, y_tr_c.sum()))], dtype=torch.float32))

    c1_models = []
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        cm = ClusterAttentionRiskModel(32, 32, 2.0, 0.25)
        opt = optim.Adam(cm.parameters(), lr=0.004, weight_decay=1e-3)
        best_pr, best_st = -1.0, None
        for ep in range(45):
            cm.train()
            for idx in np.random.permutation(len(tr_cl)):
                c = tr_cl[idx]
                pe = torch.stack([F3_t[pid2idx[p]] for p in c["post_ids"]])
                pp = torch.stack([F3_p_t[pid2idx[p]] for p in c["post_ids"]])
                rs = torch.stack([R_sc_t[pid2idx[p]] for p in c["post_ids"]])
                cs = torch.tensor([min(1.0, c["n_independent_sources"] / 5.0), c["mean_rel"], c["max_ev"]], dtype=torch.float32)
                opt.zero_grad()
                _, lg = cm(pe, pp, rs, cs)
                c_crit(lg.unsqueeze(0), torch.tensor([float(c["label"])])).backward(); opt.step()
            if (ep + 1) % 5 == 0:
                cm.eval()
                vp = []
                with torch.no_grad():
                    for c in va_cl:
                        pe = torch.stack([F3_t[pid2idx[p]] for p in c["post_ids"]])
                        pp = torch.stack([F3_p_t[pid2idx[p]] for p in c["post_ids"]])
                        rs = torch.stack([R_sc_t[pid2idx[p]] for p in c["post_ids"]])
                        cs = torch.tensor([min(1.0, c["n_independent_sources"] / 5.0), c["mean_rel"], c["max_ev"]], dtype=torch.float32)
                        vp.append(torch.sigmoid(cm(pe, pp, rs, cs)[1]).item())
                vpr = average_precision_score(y_va_c, vp)
                if vpr >= best_pr: best_pr, best_st = vpr, {k: v.clone() for k, v in cm.state_dict().items()}
        cm.load_state_dict(best_st); cm.eval()
        c1_models.append(cm)

    def score_c1(clist, iso=None):
        out = []
        with torch.no_grad():
            for c in clist:
                pe = torch.stack([F3_t[pid2idx[p]] for p in c["post_ids"]])
                pp = torch.stack([F3_p_t[pid2idx[p]] for p in c["post_ids"]])
                rs = torch.stack([R_sc_t[pid2idx[p]] for p in c["post_ids"]])
                cs = torch.tensor([min(1.0, c["n_independent_sources"] / 5.0), c["mean_rel"], c["max_ev"]], dtype=torch.float32)
                rp = float(np.mean([torch.sigmoid(cm(pe, pp, rs, cs)[1]).item() for cm in c1_models]))
                out.append(float(iso.predict([rp])[0]) if iso is not None else rp)
        return np.array(out)

    c1_val_raw = score_c1(va_cl)
    c1_iso = IsotonicRegression(out_of_bounds="clip").fit(c1_val_raw, y_va_c)
    th_c1, _ = best_f1_threshold(y_va_c, c1_iso.predict(c1_val_raw))
    m1_va = np.array([max(a5_map[p] for p in c["post_ids"]) for c in va_cl])
    th_m1, _ = best_f1_threshold(y_va_c, m1_va)

    # 2. Export Real Test Cluster Scores (139 clusters)
    jag_pids = set(df_a3[df_a3["campaign_cluster_hint"] == "CAMP_JAGAKARSA_MARTABAK_202612"]["post_id"])
    c1_te_p = score_c1(te_cl_w, iso=c1_iso)
    m1_te_p = np.array([max(a5_map[p] for p in c["post_ids"]) for c in te_cl_w])
    score_rows = []
    for c, p_c1, p_m1 in zip(te_cl_w, c1_te_p, m1_te_p):
        score_rows.append({
            "cluster_id": c["cluster_id"],
            "latest_dt_wib": c["latest_dt"],
            "platforms": c["platforms"],
            "n_posts": c["n_posts"],
            "n_independent_sources": c["n_independent_sources"],
            "label": c["label"],
            "c1_calibrated_risk": round(float(p_c1), 4),
            "c1_threshold": round(float(th_c1), 4),
            "c1_alert": int(p_c1 >= th_c1),
            "m1_risk": round(float(p_m1), 4),
            "is_jagakarsa_campaign": int(any(p in jag_pids for p in c["post_ids"])),
        })
    df_scores = pd.DataFrame(score_rows)
    df_scores.to_csv(os.path.join(OUT_DIR, "Real_Test_Cluster_Scores.csv"), index=False, encoding="utf-8-sig")

    # 3. Real Window Sensitivity (W in {24, 48, 72, 96} hours) on Real Dec 2026 Test
    df_te = df[df["split"] == "test"].copy()
    test_weeks = max(0.5, (df_te["dt"].max() - df_te["dt"].min()).total_seconds() / (7.0 * 86400.0))
    win_rows = []
    for W in [24, 48, 72, 96]:
        cl_w = build_windowed_clusters(df_te, df_a4, b2_map, window_hours=W)
        y_w = np.array([c["label"] for c in cl_w])
        p_c1_w = score_c1(cl_w, iso=c1_iso)
        p_m1_w = np.array([max(a5_map[p] for p in c["post_ids"]) for c in cl_w])
        mc1 = eval_binary(y_w, p_c1_w, th_c1)
        mm1 = eval_binary(y_w, p_m1_w, th_m1)
        fa_c1 = int(sum((y_w == 0) & (p_c1_w >= th_c1)))
        fa_m1 = int(sum((y_w == 0) & (p_m1_w >= th_m1)))
        win_rows.append({
            "window_hours": W,
            "n_clusters": len(cl_w),
            "n_pos_clusters": int(y_w.sum()),
            "c1_pr_auc": round(mc1["pr_auc"], 4),
            "c1_f1": round(mc1["f1"], 4),
            "c1_fa_per_week": round(fa_c1 / test_weeks, 2),
            "m1_pr_auc": round(mm1["pr_auc"], 4),
            "m1_f1": round(mm1["f1"], 4),
            "m1_fa_per_week": round(fa_m1 / test_weeks, 2),
        })
    df_win = pd.DataFrame(win_rows)
    df_win.to_csv(os.path.join(OUT_DIR, "Real_Window_Sensitivity.csv"), index=False, encoding="utf-8-sig")

    # 4. Real CPU Inference Runtime Benchmark (10 sweeps over 139 test clusters = 256 test posts)
    n_sweeps = 10
    t0 = time.perf_counter()
    for _ in range(n_sweeps):
        _ = build_windowed_clusters(df_te, df_a4, b2_map, window_hours=72)
    t1 = time.perf_counter()
    for _ in range(n_sweeps):
        _ = score_c1(te_cl_w, iso=c1_iso)
    t2 = time.perf_counter()
    build_ms = (t1 - t0) * 1000.0 / n_sweeps
    infer_ms = (t2 - t1) * 1000.0 / n_sweeps
    bench = {
        "hardware": platform.processor() or platform.machine(),
        "test_clusters": len(te_cl_w),
        "test_posts": len(df_te),
        "mean_cluster_build_ms": round(build_ms, 2),
        "mean_ensemble_infer_ms": round(infer_ms, 2),
        "mean_total_e2e_ms": round(build_ms + infer_ms, 2),
        "mean_ms_per_cluster": round((build_ms + infer_ms) / max(1, len(te_cl_w)), 3),
        "mean_ms_per_post": round((build_ms + infer_ms) / max(1, len(df_te)), 3),
    }
    with open(os.path.join(OUT_DIR, "Real_Runtime_Benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(bench, f, indent=2)

    print("Graph Stats:", json.dumps(graph_stats, indent=2))
    print("\nWindow Sensitivity (Real Test):")
    print(df_win.to_string(index=False))
    print("\nRuntime Benchmark (Real Test):", json.dumps(bench, indent=2))
    print("\nJagakarsa cluster score check:")
    print(df_scores[df_scores["is_jagakarsa_campaign"] == 1][["cluster_id", "n_posts", "n_independent_sources", "c1_calibrated_risk", "c1_threshold", "c1_alert"]].to_string(index=False))


if __name__ == "__main__":
    main()

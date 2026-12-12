# Model Card: RAM-TGL (Reliability-Aware Multisource Temporal Graph Learning)

## 1. Model Overview
**RAM-TGL** is a lightweight, causal temporal graph learning framework designed as a proactive **Early Warning System (EWS)** for coordinated QRIS (*Quick Response Code Indonesian Standard*) merchant fraud campaigns using open-source social media signals.

### Architectural Modules
1. **B1 — Semantic Text Encoder:** Sublinear unigram–bigram TF-IDF (`min_df=2`, `max_features=3000`, fit strictly on `train`) projected to $d_s = 64$ via L2-normalized `TruncatedSVD`.
2. **B2 — Point-in-Time Reliability Estimator & Provenance:** Computes causal post reliability $r_i(t) = 0.45 E_i(t) + 0.35 I_i(t) + 0.20 P_i(t)$ using visual/document evidence ($E_i$), firsthand independence ($I_i$), and thread-root unique author provenance ($P_i$), alongside a 3-D `missingness mask` $\bm{m}_i$.
3. **B3 — Causal Temporal Heterogeneous Graph:** Connects posts sharing `merchant_id`, `qr_ref_observed`, or `thread_root_url` strictly enforcing $t_{\mathrm{obs}}(u) \le t_{\mathrm{obs}}(v)$ (0 future edges).
4. **B4 — Heterophily-Safe Dynamic Temporal Graph Encoder:** Combines Bochner harmonic time encoding ($d_t = 16$) with **reliability-weighted residual-gated causal message passing** ($\bm{z}_v = \mathrm{LayerNorm}(\bm{W}_s \bm{s}_v + \beta_v \bm{m}_{\mathcal{N}(v)})$) to prevent over-smoothing from passive V4 audience comments in viral threads.
5. **B5 — Reliability-Gated Fusion:** Modulates temporal-semantic fusion via learned gate $\bm{g}_r(t) = \sigma(\bm{W}_g [\bm{r}_v(t)\|\bm{m}_v] + \bm{b}_g)$ trained with class-balanced BCE (`sqrt` `pos_weight`) and L2 weight decay (`2e-3`).
6. **C1 — Campaign Risk Pooling, Calibration & EWS Simulator:** Aggregates candidate clusters ($W = 72\text{h}$) via sharpened reliability-weighted attention pooling ($\gamma = 2.0$), applies non-parametric **isotonic calibration** fit strictly on `val`, and enforces escalation threshold $\tau = 0.500$ with cooldown $T_{\mathrm{cool}} = 24\text{h}$.

## 2. Training & Reproducibility Configuration
- **Ensemble Seeds (5-seed):** `[20261020, 20261021, 20261022, 20261023, 20261024]`
- **Hardware & Runtime:** Runs purely on standard CPU (no GPU required). Full end-to-end test inference over 139 clusters / 256 posts completes in **~167 ms** (~1.20 ms/cluster, ~0.65 ms/post).

## 3. Reference Performance Summary (UU PDP-Sanitized Unseen Dec 2026 Test Split)
- **Post-Level Ablation (5-seed mean, $n=229$):**
  - `F3_Reliab_Gated`: PR-AUC `0.7283`, **F1 `0.6456`** (+8.5 pts over TF-IDF+LR M1 `0.5610`; +15.4 pts over ungated temporal graph F1 `0.4917`).
  - `F4_Gated_Isotonic`: **Brier `0.0628`**, **ECE `0.0418`** (-62% calibration error reduction vs F3 `0.1107`).
- **Cluster-Level EWS (`139` test clusters, `10` positive, $\tau = 0.500$):**
  - **C1 (Proposed):** **PR-AUC `0.6288`** (highest across all baselines), ROC-AUC `0.7969`, **Precision `0.8571`**, Recall `0.6000`, **F1 `0.7059`** (+19.0 pts vs M7 `0.5161`; +35.8 pts vs M1 `0.3478`), **Brier `0.0310`**, **ECE `0.0339`**, **False Alerts `0.73`/week** (1 FP out of 129 non-fraud clusters: -96.4% vs M1 `20.51`/week; -92.3% vs M7 `9.52`/week).
- **Stress Test Robustness:**
  - **300% Rumor/Repost Noise Injection:** **0% degradation** (`F1 = 0.7059`, `0.73 FA/week`), while M1 collapses to `F1 = 0.2222` (`39.56 FA/week`).
  - **50% Metadata Loss (5-seed Monte Carlo):** Retains `F1 = 0.7298`, `PR-AUC = 0.6483`, `0.59 FA/week`.
- **Empirical Lead Time:** `+23.2 hours` ahead of official Indonesian news coverage (`CAMP_JAGAKARSA_MARTABAK_202612`, detected directly at calibrated risk `1.000`).

## 4. Intended Use, Governance & Limitations
- **Intended Use:** Operational **decision-support intelligence feed** for Payment Service Provider (PJP) / bank Fraud Detection System (FDS) analysts.
- **Out-of-Scope / Prohibited Use:** **MUST NOT** be deployed for automated permanent merchant account blocking without mandatory *human-in-the-loop* analyst verification.
- **Known Limitations:**
  1. Severe real-world class imbalance (4.4% V1 in train) and cross-platform domain shift (Instagram hard-negative complaints in train vs unseen Threads reports in test) leave 4 text-only Threads clusters without visual evidence ($E_i \le 0.5$) below the escalation threshold (Recall `0.6000` at Precision `0.8571`).
  2. TF-IDF+SVD lexical features remain sensitive to out-of-vocabulary Indonesian slang and adversarial wording; pretrained Indonesian transformers (e.g., IndoBERT) are recommended for production extension.
  3. High-volume viral repost clusters containing passive viewer commentary should still be managed under a **two-tier triage policy** (*Monitor* $0.30 \le \hat{p} < \tau$ vs *Escalate* $\hat{p} \ge \tau$) to handle future campaigns with weaker visual proof.

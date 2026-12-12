# RAM-TGL: Reliability-Aware Multisource Temporal Graph Learning for QRIS Fraud Early Warning

Official reproducibility package (source code, privacy-sanitized real-world dataset, verification module, and reference artifacts) accompanying the manuscript:

> **Reliability-Aware Multisource Temporal Graph Learning untuk Peringatan Dini Kampanye Penipuan QRIS Berbasis Sinyal Media Sosial**

---

## 1. Repository Structure

```text
release_package/
├── README.md                                 # This file
├── LICENSE                                   # MIT (code) + CC BY-NC 4.0 (de-identified data)
├── DATASET_CARD.md                           # Dataset schema (A1–A5), splits, & UU PDP anonymization
├── MODEL_CARD.md                             # RAM-TGL architecture, hyperparameters, & limitations
├── ANNOTATION_GUIDELINES.md                  # Human annotation rubric & blind QA (Cohen's kappa = 0.9571)
├── requirements.txt                          # Python package dependencies
├── reproduce_all.sh                          # One-command full reproduction & verification script
├── SHA256SUMS.txt                            # Cryptographic integrity manifest (SHA-256)
├── data/
│   └── real_annotated/                       # 1,517 de-identified posts (TikTok, Instagram, Threads) + 30 A2 news
│       ├── A1_Real_Social_Posts.csv
│       ├── A2_Real_Incident_Registry.csv
│       ├── A3_Real_Post_Annotations.csv
│       ├── A4_Real_Post_Metadata.csv
│       ├── A4_Real_Relations.csv
│       ├── A5_Real_Labels_and_Splits_EVAL_ONLY.csv
│       └── Real_Dataset_Audit_Summary.json
├── experiments/
│   ├── run_real_qris_pipeline.py             # 5-seed RAM-TGL training, ablation, EWS baselines, stress tests, lead time
│   ├── export_real_plot_data.py              # Test cluster scores, W-window sensitivity, graph stats, CPU latency
│   └── verify_causality_and_repro.py         # Automated anti-leakage, UU PDP privacy, & metric auditor
├── src/
│   ├── generate_experiment_plots.py          # 600-DPI PDF/PNG figure generator (Figures 2–4 in manuscript)
│   └── data_collection/
│       └── news_rss_collector.py             # Public Indonesian Google News RSS collector for A2 ground truth
├── results/
│   └── real_v1/                              # Reference experimental tables & JSON summaries
└── figures/                                  # Generated 600-DPI PNG/PDF plots
```

---

## 2. Quickstart: Reproduce All Results (CPU-Only, ~45 Seconds)

### Prerequisites
- Python $\ge 3.10$ (tested on Python 3.14.4, Linux x86_64 CPU — no GPU required)

### Installation & Full Reproduction
```bash
pip install -r requirements.txt
bash reproduce_all.sh
```

`reproduce_all.sh` automatically executes four stages:
1. **`experiments/run_real_qris_pipeline.py`** — Trains the 5-seed RAM-TGL ensemble (`SEEDS = [20261020..20261024]`), evaluates post-level ablations (**Table 4**), cluster-level EWS baselines (**Table 5**), stress tests (**Figure 3**), and the Jagakarsa empirical lead-time case study (**Figure 2**).
2. **`experiments/export_real_plot_data.py`** — Exports the 139 test cluster calibrated risk scores (**Figure 4**), observation window sensitivity $W \in \{24, 48, 72, 96\}$ h (**Figure 5**), causal graph statistics (**Table 2**), and CPU inference latency benchmark (**Section 4.6**).
3. **`src/generate_experiment_plots.py`** — Regenerates all 600-DPI PNG and PDF figures into `figures/`.
4. **`experiments/verify_causality_and_repro.py`** — Programmatically verifies:
   - Strict chronological split boundaries & zero cross-split thread/group/campaign leakage;
   - Complete PII sanitization compliance under **UU No. 27/2022 (PDP)**;
   - Numerical consistency of all reproduced metrics against the manuscript.

### Verify File Integrity via SHA-256
```bash
sha256sum -c SHA256SUMS.txt
```

---

## 3. Mapping Output Files to Manuscript Tables & Figures

| Manuscript Element | Generated Artifact |
|---|---|
| **Table 2 & Table 3** (Dataset & Split Audit) | `data/real_annotated/Real_Dataset_Audit_Summary.json`, `results/real_v1/Real_Graph_Stats.json` |
| **Table 4** (5-Seed Post-Level Ablation) | `results/real_v1/Real_B5_Post_Ablation_5seed.csv` |
| **Table 5** (Cluster-Level EWS Baselines) | `results/real_v1/Real_C3_Cluster_Baseline_Comparison.csv` |
| **Section 4.6** (CPU Runtime Benchmark) | `results/real_v1/Real_Runtime_Benchmark.json` |
| **Figure 2** (Jagakarsa Lead-Time +23.2 h) | `results/real_v1/Real_LeadTime_Jagakarsa_CaseStudy.json`, `figures/fig3_lead_time_timeline.pdf` |
| **Figure 3** (Stress Test: 50% Missing / 300% Repost) | `results/real_v1/Real_C3_Robustness_Stress.csv`, `figures/fig4_robustness_stress.pdf` |
| **Figure 4** (139 Test Cluster Risk Distribution) | `results/real_v1/Real_Test_Cluster_Scores.csv`, `figures/fig5_risk_score_distribution.pdf` |
| **Figure 5** (Window Sensitivity $W \in \{24..96\}$ h) | `results/real_v1/Real_Window_Sensitivity.csv` |

---

## 4. Privacy, Ethics, and Licensing
- All social media data in `data/real_annotated/` has been strictly de-identified in accordance with **UU No. 27/2022 (Indonesia Personal Data Protection Law)** (see `DATASET_CARD.md`).
- **Code** is released under the **MIT License**; **De-identified Data** is released under **CC BY-NC 4.0** (see `LICENSE`).

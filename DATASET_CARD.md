# Dataset Card: Indonesian Multisource QRIS Fraud Early-Warning Corpus (De-identified Release v1.0)

## 1. Dataset Summary
This dataset supports the manuscript *"Reliability-Aware Multisource Temporal Graph Learning untuk Peringatan Dini Kampanye Penipuan QRIS Berbasis Sinyal Media Sosial"*. It consists of **1,517 human-annotated public social media posts** collected across three Indonesian platforms (**TikTok**, **Instagram**, and **Meta Threads**) between **May 2024 and December 2026 (WIB)**, paired with **30 confirmed public Indonesian news incidents (`A2`)** from Google News RSS used exclusively as offline ground-truth confirmation timelines.

| Dimension | Value |
|---|---|
| Total annotated social posts (`A1`) | **1,517** (TikTok: 1,078 [71.1%]; Instagram: 272 [17.9%]; Threads: 167 [11.0%]) |
| Observation span | `2024-05-10` to `2026-12-10` (WIB) |
| Verified visual/document proofs ($E_i = 1.0$) | **32** posts (`2_BUKTI_VISUAL_DOKUMEN`) |
| Offline A2 confirmed news incidents | **30** public news reports (Kompas, Detik, Pojoksatu, etc.) |
| Label distribution (`A3`/`A5`) | `79` V1 (fraud indication), `1,253` V4 (non-fraud/technical/education), `185` V3/A2 (unverified/neutral) |
| Causal graph statistics (`B3`) | **3,424** entity nodes (`1,517` posts, `1,234` authors, `574` threads, `47` merchants, `44` regions, `8` QRIS refs); **3,227** `A4` relations; **4,283** causal post-to-post edges |
| Inter-annotator agreement (blind subset, $n=184$) | Binary V1 vs non-V1: **99.46% agreement**, **Cohen's $\kappa = 0.9571$** |

## 2. File Schema (`data/real_annotated/`)
- **`A1_Real_Social_Posts.csv`**: `post_id`, `platform`, `author_id` (salted hash `AUTH_*`), `published_at`, `observed_at`, `text` (PII-scrubbed), `url` (salted hash `url:*`), `thread_root_url` (salted hash `thread:*`), `reply_to_post_id`, `repost_of_post_id`, `has_media`, `annotation_batch`.
- **`A2_Real_Incident_Registry.csv`**: `incident_id`, `campaign_id`, `source_type`, `source_authority`, `confirmed_at`, `confirmed_date_wib`, `location`, `fraud_type`, `verification_status`, `title_or_summary`, `url` (public journalism RSS links).
- **`A3_Real_Post_Annotations.csv`**: `post_id`, `relevant_qris`, `claim_class`, `verification_provisional`, `evidence_level` (`0/1/2`), `evidence_label`, `source_independence_label`, `source_independence_score` (`0.0/1.0`), `campaign_cluster_hint`.
- **`A4_Real_Post_Metadata.csv`**: `post_id`, `observed_at`, `merchant_id` (pseudonymized `merchant:MERCH_*`), `region_id`, `qr_ref_observed` (pseudonymized `qris_ref:QR_*`), `thread_root_url` (salted hash `thread:*`).
- **`A4_Real_Relations.csv`**: `src`, `rel_type` (`posted`, `in_thread`, `mentions_merchant`, `mentions_region`, `mentions_qris_ref`), `dst`, `observed_at`.
- **`A5_Real_Labels_and_Splits_EVAL_ONLY.csv`**: `post_id`, `split` (`train`, `val`, `test`), `group_key` (hashed `THREAD:*` or public `CAMP_*`), `verification_provisional`, `binary_label` (`1.0` for V1, `0.0` for V4, blank for V3/unlabeled).
- **`Real_Dataset_Audit_Summary.json`**: Machine-readable audit summary of split counts, inter-annotator agreement, and release sanitization status.

## 3. Campaign-Disjoint Chronological Splits (Zero Temporal Leakage)
All splits enforce strict temporal boundaries and **zero overlap** on `thread_root_url`, `group_key`, and `campaign_cluster_hint` (verified automatically by `experiments/verify_causality_and_repro.py`):

| Split | Date Range (WIB) | Platforms | Total Posts | Labeled (V1 / V4) | Active Clusters (Pos) |
|---|---|---|---|---|---|
| **Train** | `2024-05-10` – `2026-10-31` | TikTok, Instagram | 1,183 | 1,032 (45 / 987) | 153 (23) |
| **Val** | `2026-11-03` – `2026-11-30` | TikTok, Threads | 78 | 71 (6 / 65) | 19 (5) |
| **Test** | `2026-12-01` – `2026-12-10` | TikTok, Threads | 256 | 229 (28 / 201) | 139 (10) |

## 4. Privacy & Ethical Compliance (UU No. 27/2022 PDP)
To protect personal data under Indonesia's Personal Data Protection Law (**UU No. 27/2022**) and platform Terms of Service:
1. **Account Pseudonymization:** Every `author_id` is replaced with an irreversible salted SHA-256 hash (`AUTH_*`).
2. **URL & Thread De-identification:** Social media `url`, `thread_root_url`, and URL-based `group_key` fields (which originally embedded raw `@usernames`) are replaced with consistent deterministic salted hashes (`url:*`, `thread:*`, `THREAD:*`).
3. **Entity Pseudonymization:** `merchant_id` and `qr_ref_observed` (including NMID and account references) are consistently pseudonymized (`merchant:MERCH_*`, `qris_ref:QR_*`) across `A4_Real_Post_Metadata.csv` and `A4_Real_Relations.csv`.
4. **Text PII Scrubbing:** All URLs (`<url>`), emails (`<email>`), `@mentions` (`<user>`), phone/WhatsApp numbers (`<phone>`), 9+ digit numeric IDs such as NIK/account/ticket numbers (`<num>`), and personal names/addresses from off-topic doxxing comments are systematically redacted.
5. **Offline Ground-Truth Isolation:** `A2` public news confirmations and `A5` evaluation labels are stored in separate files and never exposed to graph construction or inference features.

## 5. License & Usage Restrictions
Licensed under **CC BY-NC 4.0** for non-commercial academic research and reproducibility verification. Re-identification attempts against pseudonymized authors, URLs, or entities are strictly prohibited.

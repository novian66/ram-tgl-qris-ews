# Human Annotation Guidelines & Quality Assurance Protocol

This document summarizes the annotation rubric used to produce `data/real_annotated/A3_Real_Post_Annotations.csv` and `A5_Real_Labels_and_Splits_EVAL_ONLY.csv`.

## 1. Annotator Qualification Requirements
Annotators must meet four criteria:
1. Native Indonesian proficiency with literacy in colloquial social media slang (TikTok, Instagram, Meta Threads).
2. Practical familiarity with Indonesian digital payments (QRIS static/dynamic stickers, NMID, merchant alias verification, e-wallet/mobile banking transfer receipts).
3. Ability to inspect linked evidence (screenshots of transaction receipts, merchant QR stickers, news clips) objectively without assuming guilt from unverified rumors.
4. Strict separation from model outputs during blind labeling.

## 2. Five-Field Annotation Rubric
Each post in the corpus is labeled across five structured dimensions:

### Field 1 — QRIS Relevance (`relevant_qris`)
- `YA_QRIS`: Explicitly discusses QRIS payments, QRIS stickers, QRIS merchant/customer fraud, or QRIS transaction failures.
- `TIDAK_RELEVAN`: Unrelated banking complaints, spam/promo, personal debt/doxxing, or non-QRIS topics.

### Field 2 — Claim Category (`claim_class`)
- `merchant_qr_tampering_report`: Physical replacement/overlaying of a merchant's static QRIS sticker (e.g., charity box, food stall, retail counter).
- `fake_receipt_spoofing`: Fraudulent/edited QRIS payment confirmation screenshot or merchant alias spoofing.
- `direct_victim_report`: Firsthand report of monetary loss via QRIS scam/phishing.
- `rumor_unverified`: Secondhand warning or speculation lacking verifiable incident specifics.
- `technical_banking_issue`: Legitimate bank/app settlement failure, deducted balance, or customer service complaint without fraud actors.
- `education_warning_promo`: General fraud-awareness content, merchant advice, soundbox promos, or passive viewer commentary.

### Field 3 — Verification Status (`verification_provisional`)
- **`V1_FRAUD_INDIKASI_KUAT`** (Binary label `1.0`): Credible indication of an actual QRIS fraud incident (firsthand victim/merchant report with concrete incident details or visual proof, or linked to a confirmed A2 news incident).
- **`V4_NON_FRAUD_TEKNIS_EDUKASI`** (Binary label `0.0`): Non-fraud posts — general education, viewer comments, promos, technical bank issues, or off-topic complaints.
- **`V3_RUMOR_BELUM_TERVERIFIKASI`** (Unlabeled in binary loss): Ambiguous/unverified viral claims lacking concrete evidence or clear non-fraud framing; retained in graph structure without contaminating supervised binary labels.

### Field 4 — Evidence Level (`evidence_level` $\rightarrow E_i$)
| Code | Label | Score $E_i$ | Criteria |
|---|---|---|---|
| `0` | `0_KLAIM_UMUM_TANPA_BUKTI` | `0.0` | Generic text claim, comment, or opinion with no verifiable details. |
| `1` | `1_DETAIL_SPESIFIK_KONTEKSTUAL` | `0.5` | Provides specific contextual details (merchant name/location, exact nominal, chronology, or QR alias) without visual proof. |
| `2` | `2_BUKTI_VISUAL_DOKUMEN` | `1.0` | Attaches or documents verifiable visual/documentary evidence (transaction receipt screenshot, tampered QRIS sticker photo/video, police/news documentation). |

### Field 5 — Source Independence (`source_independence_label` $\rightarrow I_i$)
- `FIRSTHAND_VICTIM_OR_WITNESS` ($I_i = 1.0$): Original victim, targeted merchant, or direct eyewitness posting firsthand experience.
- `SECONDARY_NEWS_OR_REPOST` ($I_i = 0.0$): Repost, stitched/reaction video, or news aggregator repeating an existing viral incident.
- `COMMENT_DISCUSSION` ($I_i = 0.0$): Viewer reply/comment within an existing thread.
- `PROMO_BOT_SPAM` ($I_i = 0.0$): Automated account, spam, or promotional marketing post.

## 3. Inter-Annotator Agreement (Blind QA Subset)
To verify annotation objectivity, a blind dual-annotation audit was conducted on **$n = 184$ posts** (independent human annotator vs baseline protocol):
- **Primary Task (Binary `V1` Fraud vs Non-`V1`):** **99.46% exact agreement**, **Cohen's $\kappa = 0.9571$** (*almost perfect agreement*).
- **Auxiliary Fine-Grained Fields:** `claim_class` $\kappa = 0.7462$ (83.15%), `relevant_qris` $\kappa = 0.6553$ (84.24%), `verification_provisional` (3-class) $\kappa = 0.5911$ (85.87%), `source_independence` $\kappa = 0.5878$ (80.98%), `evidence_level` $\kappa = 0.5433$ (88.04%).
- All human-reviewed labels take precedence in final consolidation (`A3` / `A5`).

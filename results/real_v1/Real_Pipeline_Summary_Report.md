# Laporan Hasil Pelatihan Ulang Pipeline RAM-TGL pada Dataset Real (3 Platform Ber-URL)

- **Dataset:** 1.517 unggahan real teranotasi manusia (`TikTok`, `Instagram`, `Threads`, 100% ber-URL & ber-`author_id`, 32 bukti visual terverifikasi $E_i=1.0$, 30 insiden berita resmi `A2`).
- **Protokol Anti-Leakage:** *Thread- & Campaign-Disjoint Chronological Split* (`Train`: 2024-05-10..2026-10-31 [1.032 berlabel, 45 V1]; `Val`: 2026-11-03..2026-11-30 [71 berlabel, 6 V1]; `Test`: 2026-12-01..2026-12-10 [229 berlabel, 28 V1 pada TikTok + Threads tak terlihat]).
- **Waktu Eksekusi Total (5-Seed):** 81.92 detik pada CPU.

## 1. Evaluasi Post-Level & Ablation Study (5-Seed Mean ± Std pada Test Split Des 2026)

| model             |   n_seeds |   pr_auc_mean |   pr_auc_std |   roc_auc_mean |   roc_auc_std |   precision_mean |   precision_std |   recall_mean |   recall_std |   f1_mean |   f1_std |   brier_mean |   brier_std |   ece_mean |   ece_std |
|:------------------|----------:|--------------:|-------------:|---------------:|--------------:|-----------------:|----------------:|--------------:|-------------:|----------:|---------:|-------------:|------------:|-----------:|----------:|
| M1_TFIDF_LR       |         1 |        0.7733 |       0      |         0.9264 |        0      |           0.4259 |          0      |        0.8214 |       0      |    0.561  |   0      |       0.0703 |      0      |     0.12   |    0      |
| F0_Semantic       |         5 |        0.7608 |       0.0158 |         0.9157 |        0.0118 |           0.62   |          0.1388 |        0.6786 |       0.0814 |    0.6305 |   0.0321 |       0.0747 |      0.0112 |     0.1055 |    0.0299 |
| F1_Sem_TempGraph  |         5 |        0.5061 |       0.0559 |         0.8553 |        0.0159 |           0.4378 |          0.0365 |        0.5643 |       0.0614 |    0.4917 |   0.0387 |       0.1046 |      0.0145 |     0.0978 |    0.0304 |
| F2_Concat_Reliab  |         5 |        0.6072 |       0.0546 |         0.8974 |        0.021  |           0.5459 |          0.0819 |        0.6857 |       0.0827 |    0.6004 |   0.0542 |       0.0987 |      0.0167 |     0.1009 |    0.0218 |
| F3_Reliab_Gated   |         5 |        0.7283 |       0.0859 |         0.9121 |        0.0228 |           0.651  |          0.1871 |        0.6857 |       0.0886 |    0.6456 |   0.0766 |       0.0846 |      0.0105 |     0.1107 |    0.0257 |
| F4_Gated_Isotonic |         5 |        0.6174 |       0.0927 |         0.8761 |        0.0399 |           0.7418 |          0.2085 |        0.6    |       0.1588 |    0.6168 |   0.071  |       0.0628 |      0.0112 |     0.0418 |    0.0149 |

## 2. Evaluasi Cluster/Campaign-Level vs Baseline pada Test Split Des 2026 (139 klaster, 10 positif)

| model                  |   pr_auc |   roc_auc |   precision |   recall |     f1 |   brier |    ece |   threshold |   false_alerts_count |   false_alerts_per_week |
|:-----------------------|---------:|----------:|------------:|---------:|-------:|--------:|-------:|------------:|---------------------:|------------------------:|
| M0_rule_count          |   0.1147 |    0.5426 |      0.5    |      0.1 | 0.1667 |  0.1025 | 0.1906 |       0.855 |                    1 |                    0.73 |
| M1_tfidf_lr_pooled     |   0.4837 |    0.8791 |      0.2222 |      0.8 | 0.3478 |  0.0788 | 0.1453 |       0.325 |                   28 |                   20.51 |
| M2_semantic_only       |   0.1574 |    0.7318 |      0.1273 |      0.7 | 0.2154 |  0.2619 | 0.4249 |       0.565 |                   48 |                   35.17 |
| M5_temporal_graph_only |   0.2444 |    0.7977 |      0.1852 |      0.5 | 0.2703 |  0.2284 | 0.3279 |       0.785 |                   22 |                   16.12 |
| M7_concat_without_b2   |   0.5657 |    0.9318 |      0.381  |      0.8 | 0.5161 |  0.0965 | 0.1195 |       0.665 |                   13 |                    9.52 |
| C1_proposed            |   0.6288 |    0.7969 |      0.8571 |      0.6 | 0.7059 |  0.031  | 0.0339 |       0.5   |                    1 |                    0.73 |

## 3. Stress Test Robustness Nyata pada Test Split Des 2026

| scenario               | model         |   pr_auc |     f1 |   false_alerts_per_week |
|:-----------------------|:--------------|---------:|-------:|------------------------:|
| Standard_Real_Test     | C1_proposed   |   0.6288 | 0.7059 |                    0.73 |
| Standard_Real_Test     | M1_tfidf_lr   |   0.4837 | 0.3478 |                   20.51 |
| Standard_Real_Test     | M0_rule_count |   0.1147 | 0.1667 |                    0.73 |
| Missing_50%_Metadata   | C1_proposed   |   0.6483 | 0.7298 |                    0.59 |
| Missing_50%_Metadata   | M1_tfidf_lr   |   0.6567 | 0.4527 |                   20.51 |
| Missing_50%_Metadata   | M0_rule_count |   0.2744 | 0.2454 |                    0.73 |
| High_Repost_Rumor_300% | C1_proposed   |   0.6288 | 0.7059 |                    0.73 |
| High_Repost_Rumor_300% | M1_tfidf_lr   |   0.3474 | 0.2222 |                   39.56 |
| High_Repost_Rumor_300% | M0_rule_count |   0.0678 | 0.0465 |                   23.45 |

## 4. Studi Kasus Nyata: Kampanye Penimpaan Stiker QRIS Martabak Jagakarsa (`CAMP_JAGAKARSA_MARTABAK_202612`)
```json
{
  "campaign_id": "CAMP_JAGAKARSA_MARTABAK_202612",
  "n_social_posts": 16,
  "unique_authors": 16,
  "platforms": {
    "tiktok": 16
  },
  "first_social_post_wib": "2026-12-08T16:00:00+07:00",
  "second_independent_post_wib": "2026-12-08T17:30:00+07:00",
  "matched_a2_news_count": 1,
  "a2_news_confirmed_dates": [
    {
      "incident_id": "NEWS_A2_0059",
      "source_authority": "Pojoksatu",
      "confirmed_at": "2026-12-09T09:44:00+00:00",
      "title_or_summary": "Modus Penipuan Baru Bikin Melongo, Kedai Martabak di Jagakarsa Rugi Usai Kode QRIS Ditimpa Stiker Palsu"
    }
  ],
  "empirical_lead_time_hours": 23.2
}
```

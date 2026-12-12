#!/usr/bin/env python3
"""
Generate publication-quality experimental evaluation plots from the REAL human-annotated
3-platform QRIS fraud dataset results (results/real_v1/).
Saves 600-DPI PNG and PDF versions to figures/ and artefak-paper/TST_LaTeX_template/figures/.
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 10.5,
    'axes.labelsize': 11.5,
    'axes.titlesize': 12.2,
    'xtick.labelsize': 9.3,
    'ytick.labelsize': 9.3,
    'legend.fontsize': 9.3,
    'figure.titlesize': 13.0,
    'figure.dpi': 600,
    'savefig.dpi': 600,
    'savefig.bbox': 'tight',
})

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_RES_DIR = os.path.join(BASE_DIR, 'results', 'real_v1')
OUTPUT_DIRS = [os.path.join(BASE_DIR, 'figures')]
for d in OUTPUT_DIRS:
    os.makedirs(d, exist_ok=True)


def save_fig(fig, base_name):
    for d in OUTPUT_DIRS:
        fig.savefig(os.path.join(d, f'{base_name}.png'))
        fig.savefig(os.path.join(d, f'{base_name}.pdf'))
    plt.close(fig)
    print(f'Saved: {base_name}.png and .pdf')


def plot_baseline_comparison():
    df = pd.read_csv(os.path.join(REAL_RES_DIR, 'Real_C3_Cluster_Baseline_Comparison.csv'))
    name_map = {
        'M0_rule_count': 'M0: Rule Count',
        'M1_tfidf_lr_pooled': 'M1: TF-IDF + LR',
        'M2_semantic_only': 'M2: Semantic Only',
        'M5_temporal_graph_only': 'M5: Temp. Graph',
        'M7_concat_without_b2': 'M7: Concat (No B2)',
        'C1_proposed': 'Model Usulan (C1)',
    }
    df['model_name'] = df['model'].map(name_map)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    x = np.arange(len(df))
    w = 0.35

    b1 = axes[0].bar(x - w / 2, df['pr_auc'], w, label='PR-AUC', color='#2b83ba', edgecolor='black', lw=0.7)
    b2 = axes[0].bar(x + w / 2, df['f1'], w, label='F1-Score', color='#1a9850', edgecolor='black', lw=0.7)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df['model_name'], rotation=30, ha='right')
    axes[0].set_ylim(0, max(0.78, float(df[['pr_auc', 'f1']].max().max()) * 1.18))
    axes[0].set_ylabel('Skor')
    axes[0].set_title('(a) Deteksi Tingkat Klaster (PR-AUC & F1)', fontweight='bold')
    axes[0].legend(loc='upper left', frameon=True)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].annotate(f'{h:.2f}', (bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 2), textcoords='offset points', ha='center', va='bottom', fontsize=8)

    colors_b = ['#1a9850' if m == 'C1_proposed' else '#64748b' for m in df['model']]
    bars_b = axes[1].bar(x, df['ece'], color=colors_b, edgecolor='black', lw=0.7)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df['model_name'], rotation=30, ha='right')
    axes[1].set_ylim(0, df['ece'].max() * 1.22)
    axes[1].set_ylabel('ECE (Lebih Kecil Lebih Baik)')
    axes[1].set_title('(b) Galat Kalibrasi Probabilitas (ECE)', fontweight='bold')
    for bar in bars_b:
        h = bar.get_height()
        axes[1].annotate(f'{h:.3f}', (bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    colors_f = ['#1a9850' if m == 'C1_proposed' else ('#fdae61' if m == 'M0_rule_count' else '#d73027') for m in df['model']]
    bars_f = axes[2].bar(x, df['false_alerts_per_week'], color=colors_f, edgecolor='black', lw=0.7)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(df['model_name'], rotation=30, ha='right')
    axes[2].set_ylim(0, df['false_alerts_per_week'].max() * 1.2)
    axes[2].set_ylabel('False Alert / Minggu')
    axes[2].set_title('(c) Beban Operasional (False Alert / Minggu)', fontweight='bold')
    for bar in bars_f:
        h = bar.get_height()
        axes[2].annotate(f'{h:.2f}', (bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    plt.tight_layout()
    save_fig(fig, 'fig1_baseline_comparison')


def plot_ablation_study():
    df = pd.read_csv(os.path.join(REAL_RES_DIR, 'Real_B5_Post_Ablation_5seed.csv'))
    df_ab = df[df['model'] != 'M1_TFIDF_LR'].copy().reset_index(drop=True)
    labels = ['F0: Semantic', 'F1: +Temp. Graph\n(No Gate)', 'F2: +Reliab.\nConcat', 'F3: +Reliability\nGate', 'F4: +Isotonic\nCalibration']
    df_ab['lbl'] = labels[:len(df_ab)]

    fig, ax1 = plt.subplots(figsize=(8.6, 4.8))
    c1, c2 = '#1a9850', '#d73027'

    ax1.set_xlabel('Tahapan Ablation Study (5-Seed Mean, Test Split Des 2026)', fontweight='bold')
    ax1.set_ylabel('F1-Score (Post-Level)', color=c1, fontweight='bold')
    l1 = ax1.plot(df_ab['lbl'], df_ab['f1_mean'], color=c1, marker='o', lw=2.4, ms=7.5, label='F1-Score (Lebih Tinggi Lebih Baik)')
    ax1.tick_params(axis='y', labelcolor=c1)
    ax1.set_ylim(0.42, 0.78)

    ax2 = ax1.twinx()
    ax2.set_ylabel('Expected Calibration Error (ECE)', color=c2, fontweight='bold')
    l2 = ax2.plot(df_ab['lbl'], df_ab['ece_mean'], color=c2, marker='s', ls='--', lw=2.4, ms=7.5, label='ECE (Lebih Kecil Lebih Baik)')
    ax2.tick_params(axis='y', labelcolor=c2)
    ax2.set_ylim(0.0, 0.18)

    for i, val in enumerate(df_ab['f1_mean']):
        ax1.annotate(f'{val:.3f}', (i, val), textcoords='offset points', xytext=(0, 8), ha='center', fontsize=9, color=c1, fontweight='bold')
    for i, val in enumerate(df_ab['ece_mean']):
        ax2.annotate(f'{val:.3f}', (i, val), textcoords='offset points', xytext=(0, -14), ha='center', fontsize=9, color=c2, fontweight='bold')

    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc='lower left', frameon=True)
    plt.title('Ablation Study Nyata: Efek Heterofili Graf, Reliability Gate (F3), & Kalibrasi (F4)', fontweight='bold', pad=12)
    plt.tight_layout()
    save_fig(fig, 'fig2_ablation_calibration')


def plot_lead_time_timeline():
    """Linimasa empiris nyata studi kasus kampanye Martabak Jagakarsa (TikTok vs Berita Resmi A2)."""
    with open(os.path.join(REAL_RES_DIR, 'Real_LeadTime_Jagakarsa_CaseStudy.json'), 'r', encoding='utf-8') as f:
        jag = json.load(f)

    t0 = pd.to_datetime(jag['first_social_post_wib'], format='mixed', utc=True)
    t_ind2 = pd.to_datetime(jag['second_independent_post_wib'], format='mixed', utc=True)
    t_conf = pd.to_datetime(jag['a2_news_confirmed_dates'][0]['confirmed_at'], format='mixed', utc=True)

    h_first = 0.0
    h_ind2 = round((t_ind2 - t0).total_seconds() / 3600.0, 1)  # 1.5h
    h_conf = round((t_conf - t0).total_seconds() / 3600.0, 1)  # 24.7h
    lead_h = float(jag['empirical_lead_time_hours'])           # 23.2h

    fig, ax = plt.subplots(figsize=(10.6, 4.6))

    ax.axhline(0, color='#64748b', linestyle='-', linewidth=2.2, zorder=1)

    # Milestone 1: T = 0.0h (top-left, shifted cleanly left so zero touch with purple box)
    ax.scatter(h_first, 0, color='#d73027', s=210, zorder=3, edgecolor='black', lw=1.4)
    ax.annotate(
        'Unggahan Saksi Perdana (TikTok)\nPenimpaan Stiker QRIS Jagakarsa\n[8 Des 2026, 16:00 WIB | T = 0.0 jam]',
        xy=(h_first, 0), xytext=(h_first - 1.5, 0.36),
        ha='center', va='center', fontsize=8.8, fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.36', fc='white', ec='#d73027', lw=1.4),
        arrowprops=dict(arrowstyle='->', color='#d73027', lw=1.5),
    )

    # Milestone 2: T = +1.5h (bottom-left-center)
    ax.scatter(h_ind2, 0, color='#2b83ba', s=210, zorder=3, edgecolor='black', lw=1.4)
    ax.annotate(
        f'Syarat Sinyal Independen EWS Terpenuhi\n(n_ind = 2 >= k_min; Bukti Stiker QRIS Palsu)\n[8 Des 2026, 17:30 WIB | T = +{h_ind2:.1f} jam]',
        xy=(h_ind2, 0), xytext=(h_ind2 + 4.5, -0.34),
        ha='center', va='center', fontsize=9.0, fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.38', fc='white', ec='#2b83ba', lw=1.4),
        arrowprops=dict(arrowstyle='->', color='#2b83ba', lw=1.5),
    )

    # Milestone 3: T = +24.7h (bottom-right)
    ax.scatter(h_conf, 0, color='#1a9850', s=210, zorder=3, edgecolor='black', lw=1.4)
    ax.annotate(
        f'Konfirmasi Pemberitaan Media Resmi (A2)\nPojoksatu (NEWS_A2_0059)\n[9 Des 2026, 16:44 WIB | T = +{h_conf:.1f} jam]',
        xy=(h_conf, 0), xytext=(h_conf - 1.2, -0.34),
        ha='center', va='center', fontsize=9.0, fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.38', fc='white', ec='#1a9850', lw=1.4),
        arrowprops=dict(arrowstyle='->', color='#1a9850', lw=1.5),
    )

    # Lead-time arrow cleanly in upper-right quadrant (zero overlap with red box)
    mid_x = 0.5 * (h_ind2 + h_conf) + 3.2
    ax.annotate('', xy=(h_conf - 0.5, 0.09), xytext=(h_ind2 + 0.5, 0.09),
                arrowprops=dict(arrowstyle='<->', color='#7b3294', lw=2.5))
    ax.text(
        mid_x, 0.18,
        f'Lead-Time Empiris Nyata: +{lead_h:.1f} Jam\n'
        f'(Studi Kasus Martabak Jagakarsa \u2014 16 Penulis Independen)',
        ha='center', va='bottom', color='#7b3294', fontweight='bold', fontsize=9.1,
        bbox=dict(boxstyle='round,pad=0.36', fc='#f3e5f5', ec='#7b3294', lw=1.2),
    )

    ax.set_xlim(-7.5, h_conf + 6.5)
    ax.set_ylim(-0.55, 0.56)
    ax.set_yticks([])
    ax.set_xlabel('Linimasa Jam Sejak Unggahan Saksi Perdana ($t - t_{\\mathrm{first}}$)', fontweight='bold')
    ax.set_title('Linimasa Empiris Deteksi Dini Nyata: Kampanye Penimpaan Stiker QRIS Jagakarsa (Des 2026)', fontweight='bold', pad=11)

    plt.tight_layout()
    save_fig(fig, 'fig3_lead_time_timeline')


def plot_robustness_stress():
    df = pd.read_csv(os.path.join(REAL_RES_DIR, 'Real_C3_Robustness_Stress.csv'))

    scenario_order = ['Standard_Real_Test', 'Missing_50%_Metadata', 'High_Repost_Rumor_300%']
    scenario_labels = [
        'Kondisi Uji Real\n(Des 2026)',
        'Metadata Hilang\n50% (5-Seed Avg)',
        'Derau Repost &\nRumor 300%',
    ]

    models = [
        ('C1_proposed', 'Model Usulan (Reliability-Aware)', '#1a9850'),
        ('M1_tfidf_lr', 'M1 (TF-IDF + LR Baseline)', '#d73027'),
        ('M0_rule_count', 'M0 (Rule Count Baseline)', '#fdae61'),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    x = np.arange(len(scenario_order))
    w = 0.25

    for idx, (m_key, m_lbl, color) in enumerate(models):
        offset = (idx - 1) * w
        f1_vals, fa_vals = [], []
        for s in scenario_order:
            sub = df[(df['scenario'] == s) & (df['model'] == m_key)]
            f1_vals.append(float(sub['f1'].values[0]) if len(sub) else 0.0)
            fa_vals.append(float(sub['false_alerts_per_week'].values[0]) if len(sub) else 0.0)

        b_f1 = axes[0].bar(x + offset, f1_vals, w, label=m_lbl, color=color, edgecolor='black', lw=0.75)
        b_fa = axes[1].bar(x + offset, fa_vals, w, label=m_lbl, color=color, edgecolor='black', lw=0.75)

        for bar in b_f1:
            h = bar.get_height()
            axes[0].annotate(f'{h:.3f}', (bar.get_x() + bar.get_width() / 2, h),
                             xytext=(0, 3), textcoords='offset points', ha='center', va='bottom',
                             fontsize=8.3, fontweight='bold' if m_key == 'C1_proposed' else 'normal')
        for bar in b_fa:
            h = bar.get_height()
            axes[1].annotate(f'{h:.2f}', (bar.get_x() + bar.get_width() / 2, h),
                             xytext=(0, 3), textcoords='offset points', ha='center', va='bottom',
                             fontsize=8.3, fontweight='bold')

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(scenario_labels, fontweight='bold')
    axes[0].set_ylim(0.0, max(0.84, float(df['f1'].max()) * 1.18))
    axes[0].set_ylabel('F1-Score (Klaster Uji Real)')
    axes[0].set_title('(a) Retensi F1-Score di Bawah Stress Test Nyata', fontweight='bold')

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(scenario_labels, fontweight='bold')
    axes[1].set_ylim(0.0, df['false_alerts_per_week'].max() * 1.18)
    axes[1].set_ylabel('False Alert / Minggu')
    axes[1].set_title('(b) Pengendalian Lonjakan False Alert', fontweight='bold')

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=True,
               facecolor='white', edgecolor='#cbd5e1', bbox_to_anchor=(0.5, 1.04))

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, 'fig4_robustness_stress')


def plot_risk_trajectory():
    """Plot distribusi nyata skor risiko terkalibrasi C1 pada 139 klaster uji real (Des 2026)."""
    df = pd.read_csv(os.path.join(REAL_RES_DIR, 'Real_Test_Cluster_Scores.csv'))
    df['dt'] = pd.to_datetime(df['latest_dt_wib'], format='mixed')
    th = float(df['c1_threshold'].iloc[0])

    neg = df[df['label'] == 0]
    pos = df[df['label'] == 1]
    jag = df[df['is_jagakarsa_campaign'] == 1]

    fig, ax = plt.subplots(figsize=(11.2, 4.7))

    # Background zones
    ax.axhspan(th, 1.10, color='#fee2e2', alpha=0.22, zorder=0)
    ax.axhspan(0.30, th, color='#fef9c3', alpha=0.25, zorder=0)
    ax.axhspan(-0.08, 0.30, color='#e0f2fe', alpha=0.20, zorder=0)

    pct_safe = 100.0 * float((neg['c1_alert'] == 0).mean())
    n_det = int(pos['c1_alert'].sum())

    # Plot non-fraud clusters (n=129)
    ax.scatter(neg['dt'], neg['c1_calibrated_risk'], color='#64748b', alpha=0.58, s=36,
               edgecolors='#334155', linewidths=0.5, zorder=2,
               label=f'Klaster Non-Fraud / V4 (n = {len(neg)}; {pct_safe:.1f}% di bawah ambang)')

    # Plot fraud clusters (n=10)
    ax.scatter(pos['dt'], pos['c1_calibrated_risk'], color='#d73027', alpha=0.95, s=85,
               marker='D', edgecolors='black', linewidths=0.9, zorder=4,
               label=f'Klaster Indikasi Fraud / V1 (n = {len(pos)}; {n_det} terdeteksi >= {th:.3f})')

    # Threshold line
    ax.axhline(th, color='#2b83ba', linestyle='--', lw=2.0, zorder=3,
               label=fr'Ambang Eskalasi EWS ($\tau = {th:.3f}$)')
    ax.axhline(0.30, color='#d97706', linestyle=':', lw=1.4, zorder=3,
               label=r'Zona Pemantauan Analis ($\hat{p} \geq 0.30$)')

    # Annotate Jagakarsa real campaign dynamically
    if len(jag) > 0:
        jr = jag.iloc[0]
        if int(jr['c1_alert']) == 1:
            jag_txt = f"Klaster Jagakarsa (86 post,\n+23.2 jam -> Eskalasi C1 = {jr['c1_calibrated_risk']:.2f})"
            jag_y = 0.72
            jag_fc, jag_ec, jag_col = '#f0fdf4', '#15803d', '#166534'
        else:
            jag_txt = 'Klaster Jagakarsa (86 post,\n70 komentar pasif -> zona Monitor)'
            jag_y = 0.49
            jag_fc, jag_ec, jag_col = '#fffbeb', '#d97706', '#92400e'
        ax.annotate(
            jag_txt,
            xy=(jr['dt'], jr['c1_calibrated_risk']),
            xytext=(jr['dt'] - pd.Timedelta(hours=36), jag_y),
            ha='center', va='center', fontsize=8.5, fontweight='bold', color=jag_col,
            bbox=dict(boxstyle='round,pad=0.3', fc=jag_fc, ec=jag_ec, lw=1.1),
            arrowprops=dict(arrowstyle='->', color=jag_ec, lw=1.3),
            zorder=5,
        )

    # Annotate top cross-platform Threads True Positives caught by visual proof
    tp_threads = pos[(pos['c1_alert'] == 1) & (pos['is_jagakarsa_campaign'] == 0)].sort_values('dt')
    if len(tp_threads) >= 3:
        r_mid = tp_threads.iloc[2]
        ax.annotate(
            'Kasus Threads Berbukti Visual\n(lolos TF-IDF, tertangkap C1 = 1.00)',
            xy=(r_mid['dt'], r_mid['c1_calibrated_risk']),
            xytext=(r_mid['dt'] - pd.Timedelta(hours=68), 0.77),
            ha='center', va='center', fontsize=8.5, fontweight='bold', color='#991b1b',
            bbox=dict(boxstyle='round,pad=0.3', fc='#fef2f2', ec='#dc2626', lw=1.1),
            arrowprops=dict(arrowstyle='->', color='#dc2626', lw=1.3),
            zorder=5,
        )

    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    plt.xticks(rotation=20, ha='right')

    ax.set_ylabel(r'Skor Probabilitas Risiko Terkalibrasi $\hat{p}(t)$', fontweight='bold')
    ax.set_xlabel('Waktu Observasi Klaster Uji Real (1\u201310 Desember 2026, WIB)', fontweight='bold')
    ax.set_title('Sebaran Skor Risiko Terkalibrasi pada 139 Klaster Uji Real (TikTok & Threads)', fontweight='bold', pad=11)
    ax.set_ylim(-0.08, 1.12)
    ax.legend(loc='center left', bbox_to_anchor=(0.01, 0.36), frameon=True, facecolor='white', framealpha=0.95)

    plt.tight_layout()
    save_fig(fig, 'fig5_risk_score_distribution')


if __name__ == '__main__':
    print('Generating verified REAL-DATA publication figures...')
    plot_baseline_comparison()
    plot_ablation_study()
    plot_lead_time_timeline()
    plot_robustness_stress()
    plot_risk_trajectory()
    print('All real-data figures generated successfully!')

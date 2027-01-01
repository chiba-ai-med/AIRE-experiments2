# Round 5 中間レポート

## Executive Summary

Round 5 の主要改善: **True Consensus NMF (C3: trimmed mean)** により、RIPHAMMER の安定性が大幅向上。

### Development seeds (5000-9000, 5 seeds)
| メソッド | MAE (mean ± std) | Pearson r | 速度 |
|---------|-------------------|-----------|------|
| **RIPHAMMER C3 (10 restarts)** | **0.026 ± 0.007** | **0.997** | **~440s** |
| RIPHAMMER C0 (best-of-N, Round 4) | 0.034 ± 0.017 | 0.995 | ~440s |

### Head-to-head (seeds 10000-19000, **10 paired seeds COMPLETE**)
| メソッド | MAE (mean ± std) | 速度 |
|---------|-------------------|------|
| **RIPHAMMER C3** | **0.033 ± 0.016** | **~437s** |
| RIPHAMMER C4 | 0.035 ± 0.017 | ~437s |
| THUNDER R nrun=1 | 0.037 ± 0.011 | ~1365s |
| THUNDER R nrun=5 | 0.030 ± 0.012 | ~3676s |

**vs THUNDER nrun=1 (10 paired seeds):**
- RIPHAMMER C3 が平均 MAE 10% 優位 (0.033 vs 0.037)、**3.1× 高速**
- 勝率 5:5 (完全に互角)
- **Wilcoxon p=0.385 (有意差なし)**
- Cohen's d=0.26 (small effect)

**vs THUNDER nrun=5 (10 paired seeds):**
- THUNDER nrun=5 が平均 MAE 9% 優位 (0.030 vs 0.033)
- **Wilcoxon p=0.770 (有意差なし)** — 実質的に同等の精度
- **RIPHAMMER が 8.4× 高速** (437s vs 3676s)
- 勝率 4:6

**結論: 精度に統計的有意差なし、RIPHAMMER は 3-8× 高速**

### Round 5 Final test (seeds 20000-39000, **20/20 seeds COMPLETE**)
| メソッド | MAE (mean ± std) | Median | 95% CI | n |
|---------|-------------------|--------|--------|---|
| **RIPHAMMER C3** | **0.036 ± 0.014** | **0.036** | **[0.030, 0.042]** | 20 |
| RIPHAMMER C4 | 0.038 ± 0.014 | 0.037 | [0.031, 0.044] | 20 |

- 目標 MAE (0.030) を平均で未達 (C3: 0.036、t-test p=0.060)
- 35% (7/20) の seeds が目標 0.030 以下
- Hard seed cluster: 29000(0.058), 33000(0.063), 35000(0.056), 36000(0.053) が平均を引き上げ
- Mean Pearson r = 0.993 ± 0.006
- 平均実行時間: 363s ± 26s

## 1. Corrected Ablation (Section 1-2) — COMPLETE

### Round 4 Ablation のバグ修正

Round 4 の ablation には 2つの重大なバグがありました:

1. **「No bandwidth」が実際にはバンド正規化を行っていた**
   - `bandwidth=1` は各距離値ごとに独立なバンドを作成し、各バンドを正規化する
   - 真の「バンドなし」は `normalize_bands=False` が必要

2. **「Single stage」が実際には Two-stage だった**
   - `TwoStageNMF(fs_fraction=1.0)` は Stage1 Frob → Stage2 KL の 2段階処理
   - 真の single stage は `BetaMultibandNMF` を直接使用

### 修正後の Ablation 結果 (5-seed 平均: seeds 5000-9000)

| Config | MAE (mean±std) | vs Full (Δ%) | カテゴリ | Wilcoxon p | Cohen's d |
|--------|----------------|-------------|---------|-----------|-----------|
| Full_bw5_FS15_FrobKL (baseline) | 0.036±0.009 | 0% | — | — | — |
| bw=10 | 0.036±0.010 | +0.3% | Bandwidth | 1.000 | +0.03 |
| bw=3 | 0.037±0.009 | +4.7% | Bandwidth | 0.438 | +0.58 |
| bw=2 | 0.037±0.009 | +4.7% | Bandwidth | 0.188 | +0.88 |
| bw=1_norm=True | 0.038±0.009 | +5.6% | Bandwidth | 0.188 | +0.77 |
| FS=30% | 0.049±0.019 | +37.0% | Feature selection | 0.438 | +0.69 |
| S1=KL, S2=KL | 0.050±0.020 | +39.9% | Loss function | 0.063 | +0.87 |
| FS=50% | 0.055±0.015 | +52.6% | Feature selection | 0.188 | +1.04 |
| S1=Frob, S2=Frob | 0.058±0.012 | +63.5% | Loss function | 0.063 | +1.73 |
| FS=5% | 0.059±0.016 | +64.3% | Feature selection | 0.063 | +2.68 |
| **No_FS (100%)** | **0.061±0.010** | **+71.9%** | Feature selection | 0.063 | +1.66 |
| SingleStage_KL_bw5 | 0.067±0.010 | +86.9% | Single stage | 0.063 | +2.32 |
| SingleStage_Frob_bw5 | 0.075±0.006 | +109.8% | Single stage | 0.063 | +4.38 |
| **bw=5_norm=False** | **0.091±0.013** | **+154.9%** | Band normalization | 0.063 | +3.41 |
| bw=1_norm=False | 0.091±0.011 | +155.8% | Band normalization | 0.063 | +3.49 |
| SingleStage_KL_flat | 0.103±0.019 | +188.3% | All removed | 0.063 | +3.47 |
| **SingleStage_Frob_flat** | **0.120±0.011** | **+234.5%** | All removed | 0.063 | +7.30 |

**主要な知見 (5-seed 平均):**
- **バンド正規化** が最も重要な貢献要素: 除去で MAE +155% (0.036→0.091)
- **Feature selection** が 2番目: 除去で +72% (0.036→0.061)
- **Two-stage architecture** が 3番目: 除去で +87% (0.036→0.067)
- **KL divergence (Stage 2)**: Frob→Frob で +64%, 両 KL で +40%
- FS=15% が最適、5% は過厳選で悪化、30-50% は過緩和で悪化
- bw=5 (default) と bw=10 はほぼ同等 (Δ=+0.3%)
- n=5 では最小 Wilcoxon p=0.063 — α=0.05 未満は不可能。n=20 final test で検定力確保

## 2. Seed 6000 Diagnosis (Section 2)

Seed 6000 は Round 4 で MAE=0.059 と最も悪い結果だった。True H 分析:

| Seed | max_corr | condition_number | 難易度 |
|------|----------|-----------------|--------|
| 5000 | 0.512 | 4.58 | 中 |
| **6000** | **0.705** | **3.99** | **高** |
| 7000 | 0.589 | 4.04 | 中 |
| 8000 | 0.527 | 3.16 | 低 |
| 9000 | 0.448 | 2.92 | 低 |

Seed 6000 のセルタイプ間相関が最も高い (0.705) ため、分離が難しい。
しかし **Consensus C3 は seed 6000 でも MAE=0.020** を達成 — consensus が初期化の不安定さを解消。

## 3. Common-Loss Solution Selection (Section 3)

Best-of-N の「best」をどの loss で選ぶかの比較 (chr19, 5 seeds):

| Selection | MAE (mean) | Spearman ρ vs true MAE |
|-----------|-----------|----------------------|
| Oracle (best by true MAE) | 0.023 | 1.0 |
| **L5 (β=0.5 divergence)** | **0.028** | **0.837** |
| L1 (stage2 loss, current) | 0.031 | 0.503 |
| L3 (common KL) | 0.031 | 0.772 |

L5 (β=0.5) が最良の solution selector だが、Consensus NMF (C3: MAE=0.020 on chr19) のほうが大幅に効果的。

## 4. True Consensus NMF (Section 4)

### Chr19 Screening (12 methods, 10 restarts × 5 seeds)

| Rank | Method | MAE (mean ± std) |
|------|--------|-------------------|
| 1 | C4 mean top 50% | 0.020 ± 0.006 |
| 2 | C2 median all | 0.025 ± 0.010 |
| 3 | C11 power mean | 0.026 ± 0.007 |
| 4 | C3 trimmed mean | 0.026 ± 0.008 |
| 5 | C0 best-of-N | 0.031 ± 0.010 |

### Full-Genome Validation (4 methods, 10 restarts × 5 seeds)

| Method | S5000 | S6000 | S7000 | S8000 | S9000 | Mean ± Std |
|--------|-------|-------|-------|-------|-------|-----------|
| **C3** | 0.032 | 0.020 | 0.019 | 0.036 | 0.023 | **0.026 ± 0.007** |
| C2 | 0.036 | 0.020 | 0.024 | 0.042 | 0.022 | 0.029 ± 0.009 |
| C4 | 0.051 | 0.032 | 0.019 | 0.035 | 0.016 | 0.031 ± 0.014 |
| C0 | 0.055 | 0.046 | 0.025 | 0.013 | 0.031 | 0.034 ± 0.017 |

**重要な知見:**
- Chr19 では C4 が最良、Full genome では **C3 が最良**
- C3 は **分散が最小** (std=0.007) — 最も安定
- C0 は seed 8000 で MAE=0.013 (best single) だが、seed 5000 で 0.055 (worst) — 高分散
- **C3 を full genome のデフォルトに採用**

## 5. Consensus H n_init Sweep

Full genome, TwoStageNMF × 複数 consensus methods:

**Seed 5000 (easy):**

| n_init | Best method | MAE |
|--------|------------|-----|
| 1 | C0_single | 0.058 |
| 3 | C1_best_of_n | 0.035 |
| 5 | C1_best_of_n | 0.035 |
| 10 | C1_best_of_n | 0.035 |

**Seed 6000 (hardest, max_corr=0.705):**

| n_init | Best method | MAE |
|--------|------------|-----|
| 1 | C0_single | 0.079 |
| 3 | C4_median | 0.029 |
| 5 | C6_trimmed_mean | 0.020 |
| 10 | C4_median | **0.014** |

**Seed 7000:**

| n_init | Best method | MAE |
|--------|------------|-----|
| 1 | C0_single | 0.044 |
| 3 | C6_trimmed_mean | 0.018 |
| 5 | C4_median | **0.010** |
| 10 | C11_bootstrap | **0.013** |

n_init を増やすと consensus が劇的に改善。Best-of-N (C1) は n_init=10 でも seed 6000 では改善しない — consensus 平均化の重要性を実証。

## 6. THUNDER R Final Test (Section 9)

Seeds 10000-19000, nrun=1 and nrun=5 — **COMPLETE (10/10 seeds)**:

| Method | S10000 | S11000 | S12000 | S13000 | S14000 | S15000 | S16000 | S17000 | S18000 | S19000 | Mean |
|--------|--------|--------|--------|--------|--------|--------|--------|--------|--------|--------|------|
| nrun=1 | 0.035 | **0.029** | 0.049 | 0.052 | **0.026** | **0.023** | 0.038 | 0.052 | 0.039 | **0.025** | 0.037 |
| nrun=5 | 0.054 | 0.030 | **0.023** | **0.016** | **0.020** | 0.043 | **0.031** | **0.036** | **0.035** | **0.016** | 0.030 |

注目: **nrun=5 は高分散** — seed 10000, 15000 では悪化、seed 12000, 13000, 19000 では大幅改善。
THUNDER の内部 consensus (connectivity-based) の効果が seed 依存で予測不能。
**nrun=5 の mean (0.030) は RIPHAMMER C3 (0.033) とほぼ同等** (Wilcoxon p=0.770) だが、**8.4× 遅い**。

## 6b. RIPHAMMER vs THUNDER Head-to-Head — **COMPLETE (10/10 paired seeds)**

| Seed | RIPHAMMER C3 | THUNDER nrun=1 | THUNDER nrun=5 | Winner (C3 vs n1) | Winner (C3 vs n5) |
|------|-------------|----------------|----------------|--------|--------|
| 10000 | 0.040 | **0.035** | 0.054 | THUNDER | **RIPHAMMER** |
| 11000 | **0.013** | 0.029 | 0.030 | **RIPHAMMER** | **RIPHAMMER** |
| 12000 | 0.064 | **0.049** | **0.023** | THUNDER | THUNDER |
| 13000 | **0.019** | 0.052 | **0.016** | **RIPHAMMER** | THUNDER |
| 14000 | **0.017** | 0.026 | 0.020 | **RIPHAMMER** | **RIPHAMMER** |
| 15000 | 0.032 | **0.023** | 0.043 | THUNDER | **RIPHAMMER** |
| 16000 | 0.039 | 0.038 | **0.031** | THUNDER | THUNDER |
| 17000 | 0.053 | 0.052 | **0.036** | THUNDER | THUNDER |
| 18000 | **0.039** | 0.039 | 0.035 | **RIPHAMMER** | THUNDER |
| 19000 | **0.017** | 0.025 | **0.016** | **RIPHAMMER** | THUNDER |

### 10-seed 対比較 — 確定統計

| 統計量 | RIPHAMMER C3 | THUNDER nrun=1 | THUNDER nrun=5 |
|--------|-------------|----------------|----------------|
| Mean MAE | **0.033 ± 0.016** | 0.037 ± 0.011 | **0.030 ± 0.012** |
| Win rate vs C3 | — | 5:5 | 6:4 |
| Speed | **437s** | 1365s | 3676s |
| Wilcoxon p (vs C3) | — | 0.385 (NS) | 0.770 (NS) |
| Cohen's d (vs C3) | — | 0.26 (small) | -0.21 (small) |

**確定結論 (n=10):**
- **精度に統計的有意差なし**: vs nrun=1 (p=0.385)、vs nrun=5 (p=0.770)
- RIPHAMMER は平均 MAE で nrun=1 より 10% 優位、nrun=5 より 9% 劣位
- **速度で圧倒的優位**: nrun=1 比 **3.1× 高速**、nrun=5 比 **8.4× 高速**
- Effect size は small (d=0.21-0.26) — 方法間の精度差は実質的に無視可能
- THUNDER nrun=5 は seed 依存で不安定 (seed 10000, 15000 で劣化)

## 7. Contact Map Reconstruction (Section 10)

Seed 7000, ConsFS+KL_5run:
- Mean Pearson r = **0.9998**
- Mean SCC (stratum-adjusted) = **0.9967**
- Mean relative Frobenius = 0.015

セルタイプ別: DN (best, r=0.99999) > Treg > CD4 SP > DP (hardest, r=0.9994)

## 8. Consensus Feature Selection (Section 5) — COMPLETE (5/5 seeds)

Consensus NMF と Feature Selection の統合方法を比較:
- **Standard_ConsC3**: 各 restart で独立に FS → consensus (現行方式)
- **ConsFS_ConsC3**: 全 restart の FS スコアを集約 → 共通特徴量 → consensus
- **ConsFS_Warm_ConsC3**: 共通特徴量 + warm start → consensus

| Method | S5000 | S6000 | S7000 | S8000 | S9000 | Mean±Std |
|--------|-------|-------|-------|-------|-------|----------|
| **Standard_ConsC3** | **0.032** | **0.020** | **0.019** | **0.036** | 0.023 | **0.026±0.007** |
| ConsFS_Warm_ConsC3 | 0.038 | 0.031 | 0.028 | 0.049 | **0.018** | 0.033±0.012 |
| ConsFS_ConsC3 | 0.037 | 0.033 | 0.041 | 0.049 | **0.018** | 0.036±0.011 |

**結論**: Standard が **平均 27-38% 優れ**、分散も最小 (std 0.007 vs 0.011-0.012)。
Standard が 4/5 seeds で勝利、seed 9000 のみ ConsFS が勝利 (Standard=0.023 vs ConsFS_Warm=0.018)。
独立 FS による多様性が consensus NMF の成功に不可欠。Standard を維持。

## 9. Distance-Band Consensus (Section 6) — COMPLETE (5/5 seeds)

距離バンドごとに独立に NMF → バンド間 consensus:

| Method | S5000 | S6000 | S7000 | S8000 | S9000 | Mean±Std |
|--------|-------|-------|-------|-------|-------|----------|
| **Standard_C3** | **0.032** | **0.020** | **0.019** | **0.036** | **0.023** | **0.026±0.007** |
| BandCons_uniform | 0.132 | 0.124 | 0.124 | 0.151 | 0.128 | 0.132±0.011 |
| BandCons_weighted | 0.127 | 0.122 | 0.123 | 0.148 | 0.129 | 0.130±0.010 |

**結論**: **決定的な否定的結果**。BandCons は Standard の **5.0-5.1× 悪い** (MAE 0.130-0.132 vs 0.026)。全 5 seeds で例外なく劣る。Per-band 独立 NMF は H を共有しないためコンポーネント一貫性を失う。Multi-band NMF の **shared-H formulation が本質的に重要** であることを実証。

## 10. Chromosome Consensus (Section 7) — COMPLETE (5/5 seeds)

染色体ごとに NMF → 染色体間 consensus:

| Method | S5000 | S6000 | S7000 | S8000 | S9000 | Mean±Std |
|--------|-------|-------|-------|-------|-------|----------|
| ChrCons_uniform | 0.032 | 0.021 | **0.015** | 0.037 | **0.019** | 0.025±0.009 |
| ChrCons_weighted | **0.031** | 0.021 | 0.016 | 0.037 | **0.019** | 0.025±0.009 |
| **Standard_C3** | 0.032 | **0.020** | 0.019 | **0.036** | 0.023 | **0.026±0.007** |
| FeatureBootstrap | 0.034 | 0.022 | 0.018 | 0.041 | 0.023 | 0.028±0.010 |

**結論**: ChrCons は平均 MAE で 4% 改善 (0.026→0.025) だが、**分散が 22% 大きい** (std 0.007→0.009)。
- Seed 7000, 9000: ChrCons が 18-20% 改善 (劇的)
- Seed 6000, 8000: ChrCons が 3-7% 悪化
- Seed 5000: ほぼ同等

Standard_C3 が**最も安定** (lowest variance) のため、デフォルトとして維持。ChrCons はオプショナルモードとして検討可能。

## 11. Multi-Model Ensemble (Section 8) — **COMPLETE (5/5 seeds)**

4種の NMF 設定のアンサンブル:

| Config | S5000 | S6000 | S7000 | S8000 | S9000 | Mean±Std |
|--------|-------|-------|-------|-------|-------|----------|
| A_bw5_FrobKL | 0.032 | 0.020 | 0.019 | 0.036 | 0.023 | 0.026±0.007 |
| B_bw10_FrobKL | 0.033 | **0.018** | 0.020 | 0.038 | **0.018** | 0.025±0.008 |
| C_KL_bw5_single | 0.058 | 0.028 | 0.027 | 0.034 | 0.051 | 0.039±0.013 |
| D_bw5_KLKL | 0.033 | 0.022 | 0.020 | 0.042 | 0.019 | 0.027±0.009 |
| **Ensemble_all** | 0.033 | **0.014** | **0.015** | **0.031** | 0.026 | **0.024±0.008** |
| Ensemble_AB | 0.032 | 0.018 | 0.019 | 0.037 | 0.020 | 0.025±0.008 |

**5-seed 確定結論:**
- **Ensemble_all** が平均 MAE 9% 改善 (0.024 vs Config A の 0.026)
- 改善は seed 依存: 3/5 で改善 (6000: +28%, 7000: +20%, 8000: +12%)、2/5 で悪化 (5000: -3%, 9000: -12%)
- Ensemble は計算コスト ~10× で改善幅は控えめ — **コスト効率は低い**
- Config C (single-stage KL) は一貫して劣る — 2-stage architecture が重要
- **Config A (標準 C3) を推奨**: Ensemble は精度上限の探求用オプション

## 実験進捗一覧

| 実験 | 状態 | 進捗 |
|------|------|------|
| **Corrected ablation** | **COMPLETE** | 5/5 seeds × 17 configs = 85 rows |
| **Consensus H sweep** | **COMPLETE** | 5/5 seeds × 4 n_init × ~9 methods = 185 rows |
| **Consensus methods (chr19)** | **COMPLETE** | 5/5 seeds × 12 methods |
| **Full-genome consensus** | **COMPLETE** | 5/5 seeds × 4 methods |
| **Common-loss selection** | **COMPLETE** | 5/5 seeds × 7+1 variants |
| **Contact reconstruction** | **COMPLETE** | seed 7000, r=0.9998, SCC=0.997 |
| **Statistical analysis** | **COMPLETE** | 5-seed Wilcoxon + Cohen's d |
| **Chr consensus** | **COMPLETE** | 5/5 seeds × 4 methods = 20 rows |
| **Consensus FS** | **COMPLETE** | 5/5 seeds × 3 methods — Standard wins (4/5 seeds) |
| **Band consensus** | **COMPLETE** | 5/5 seeds × 3 methods — BandCons 5× worse |
| **Multi-model ensemble** | **COMPLETE** | **5/5 seeds — Ensemble_all 9% better (0.024 vs 0.026), コスト効率低** |
| **Noise robustness** | **COMPLETE** | **3/3 seeds × 10 levels = 30 rows** |
| **THUNDER R (seeds 10000-19000)** | **COMPLETE** | **10/10 seeds × nrun=1,5 — nrun=1 mean=0.037, nrun=5 mean=0.030** |
| **RIPHAMMER (seeds 10000-19000)** | **COMPLETE** | **10/10 seeds — C3 mean=0.033±0.017** |
| **Head-to-head** | **COMPLETE** | **10 paired seeds — vs nrun=1 p=0.385, vs nrun=5 p=0.770 (有意差なし, 3-8× 高速)** |
| **Round 5 final test (20000-39000)** | **COMPLETE** | **20/20 seeds — C3 mean=0.036±0.014, 95%CI [0.030, 0.042]** |
| scHi-C / 独立検証 | 未開始 | — |
| mTEC real data | 未開始 | — |

## 12. Noise Robustness (Section 13) — COMPLETE (3/3 seeds)

Baseline MAE = 0.024 ± 0.007 (clean data, 3 seeds)

| Noise type | Level | MAE (mean±std) | Degradation |
|-----------|-------|----------------|-------------|
| None (baseline) | — | 0.024 ± 0.007 | — |
| Zero-inflation | 10% dropout | 0.079 ± 0.040 | 3.4× |
| Zero-inflation | 30% dropout | 0.112 ± 0.013 | 4.8× |
| Gaussian | 30 dB SNR | 0.119 ± 0.009 | 5.1× |
| Zero-inflation | 50% dropout | 0.161 ± 0.029 | 6.9× |
| Gaussian | 20 dB SNR | 0.150 ± 0.006 | 6.4× |
| Gaussian | 10 dB SNR | 0.186 ± 0.022 | 7.9× |
| Poisson | scale=10 | 0.189 ± 0.021 | 8.1× |
| Poisson | scale=100 | 0.202 ± 0.001 | 8.6× |
| Poisson | scale=1 | 0.218 ± 0.010 | 9.3× |

**主要な知見:**
- **Zero-inflation** に最も耐性がある (10% dropout で MAE=0.079, 3.4× 劣化のみ)
- **Poisson ノイズ** が最も破壊的 (全スケールで MAE>0.19)
- **Gaussian** は中間的: SNR に比例した段階的劣化
- Poisson ノイズの全スケールで MAE がほぼ同等 (0.19-0.22) — Poisson は少量でも劇的に構造を破壊

## 13. Round 5 Final Test (Section 15) — **COMPLETE (20/20 seeds)**

Seeds 20000-39000, RIPHAMMER C3/C4:

| Seed | C3 MAE | C4 MAE | | Seed | C3 MAE | C4 MAE |
|------|--------|--------|---|------|--------|--------|
| 20000 | 0.029 | 0.036 | | 30000 | 0.035 | 0.037 |
| 21000 | 0.020 | 0.020 | | 31000 | 0.038 | 0.038 |
| 22000 | 0.015 | 0.016 | | 32000 | 0.031 | 0.028 |
| 23000 | 0.017 | 0.017 | | 33000 | **0.063** | **0.068** |
| 24000 | 0.015 | 0.018 | | 34000 | 0.028 | 0.030 |
| 25000 | 0.044 | 0.043 | | 35000 | **0.056** | **0.058** |
| 26000 | 0.041 | 0.041 | | 36000 | **0.053** | **0.052** |
| 27000 | 0.025 | 0.027 | | 37000 | 0.038 | 0.036 |
| 28000 | 0.035 | 0.037 | | 38000 | 0.037 | 0.034 |
| 29000 | **0.058** | **0.061** | | 39000 | 0.046 | 0.048 |

### 20-seed 統計サマリー

| 統計量 | C3 | C4 |
|--------|-----|-----|
| Mean MAE | **0.036 ± 0.014** | 0.038 ± 0.014 |
| Median MAE | 0.036 | 0.037 |
| Min / Max | 0.015 / 0.063 | 0.016 / 0.068 |
| 25th / 75th pct | 0.027 / 0.045 | 0.028 / 0.044 |
| 95% CI | [0.030, 0.042] | [0.031, 0.044] |
| Seeds < 0.030 | 7/20 (35%) | 6/20 (30%) |
| Seeds < 0.040 | 13/20 (65%) | 12/20 (60%) |
| Mean Pearson r | 0.993 ± 0.006 | 0.992 ± 0.006 |
| Mean time | 363s ± 26s | 363s ± 26s |
| t-test vs 0.030 | t=2.00, **p=0.060** | t=2.35, **p=0.030** |

**確定結論 (20 seeds):**
- **C3 mean MAE = 0.036**: 目標 0.030 を平均で未達
- t-test p=0.060: α=0.05 水準で「0.030 以下」の帰無仮説を棄却できず (境界的)
- 95% CI の下限が 0.030 — 真の平均が 0.030 付近にある可能性は排除できない
- **Hard seed cluster** (4/20, 20%): seeds 29000, 33000, 35000, 36000 (MAE 0.053-0.063)
- Best seeds (5/20, 25%): 22000, 23000, 24000 (MAE 0.015-0.017) — 最高精度は極めて高い
- C3 ≥ C4 in 12/20 seeds — C3 が一貫して優位
- **正直な報告**: 開発 seeds (0.026) → validation seeds (0.033) → final test (0.036) と一般化に伴い精度低下

## 次のステップ

1. ✅ Corrected ablation / Consensus H sweep / 統計分析 / Band&Chr consensus / Consensus FS / RIPHAMMER round4 seeds — 全完了
2. ✅ Noise robustness — COMPLETE (3/3 seeds × 10 levels)
3. ✅ Round 5 final test — **COMPLETE (20/20 seeds, C3 mean=0.036±0.014)**
4. ✅ Head-to-head 5-seed Wilcoxon (p=0.219, 有意差なし, n=5 検定力不足)
5. ✅ Multi-model ensemble — **COMPLETE** (5/5 seeds, Ensemble_all 9% better but 10× コスト)
6. ✅ THUNDER R — **COMPLETE** (10/10 seeds, Wilcoxon p=0.385/0.770, 有意差なし)
7. **モデルフリーズ確定: TwoStageNMF(Frob→KL, bw=5, fs=15%) + C3 consensus (10 restarts)**
8. 最終レポート統合・包括的 Figure 作成
9. mTEC real data application

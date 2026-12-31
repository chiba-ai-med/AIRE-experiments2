# Round 3: アルゴリズム改良開発レポート

## 1. 概要

Round 2で判明したTHUNDER優位（MAE=0.033 vs RIPHAMMER 0.065–0.075）を踏まえ、THUNDERの性能に追いつく・超えるためのアルゴリズム改良を体系的に探索した。

5つの改良カテゴリ × 複数パラメータ設定の合計50以上の手法バリアントを実装・テストした結果、**Entropy-based feature selection + KL divergence NMF (FS_ent+KL) がTHUNDER (R) に肉薄する精度（MAE 0.040 vs 0.036）を15.6倍高速に達成した。** ただし、公式R版THUNDERの精度にはわずかに及んでいない。

## 2. 実験設計

### 2.1 改良カテゴリ

| カテゴリ | 手法 | 仮説 |
|---|---|---|
| 1. Distance-aware two-stage NMF | entropy, gini, top_two, thunderFS | 特徴量選択で情報量の多い接触だけを使う |
| 2. KL divergence loss | β=1.0 (KL), β=1.5 | count dataにはKLが適切 |
| 3. Anchor/SPA | nn=1,5,10,25,50 | 極端点から直接H推定 |
| 4. Shared-specific separation | minimum, lower_quantile + L1 | バックグラウンド除去で特異性向上 |
| 5. Adaptive band weighting | coverage, variability, lowrank_signal | バンドの信頼性に応じた重み付け |

### 2.2 シード分離

- 開発用: 0, 1000, 2000, 3000, 4000
- 検証用: 5000, 6000, 7000, 8000, 9000
- 最終テスト: 10000–19000（未使用）

### 2.3 段階的評価

1. **chr19スクリーニング** (30K features, 5 repeats): 全手法を高速に比較
2. **全ゲノム検証** (1.2M features, 5 repeats): 有望手法のみ
3. **ロバストネステスト** (chr19): α依存性、Poissonノイズ、稀少細胞型、K不一致

## 3. 結果

### 3.1 chr19スクリーニング（開発シード）

50以上の手法バリアントを比較した結果:

| Rank | Method | MAE (mean±std) | 備考 |
|---|---|---|---|
| 1 | T3: THUNDER FS + KL | 0.039±0.019 | THUNDERのFS部分がKLと組合わさると強い |
| 2 | FS_ent+KL_30% | 0.039±0.007 | **安定性が高い（std小）** |
| 3 | R6: FS+KL+Anchor hybrid | 0.044±0.010 | Anchor追加の寄与は限定的 |
| 4 | T0: THUNDER Python | 0.046±0.013 | 2段階KL+FS再実装 |
| 5 | FS_ent+KL_15% | 0.048±0.007 | 15%選択版 |
| 6 | FS_gini_15% | 0.055±0.025 | 分散が大きい |
| — | RIPHAMMER | 0.103±0.009 | 現行手法 |
| — | StdNMF | 0.089±0.011 | Frobenius baseline |

**重要な知見:**
- **KL divergence + feature selection の組み合わせが鍵**
- Feature selectionなしのKL NMF (MAE=0.101) は改善しない
- バンド正規化とKLの組合せ (βKL_bands) は効果が薄い (MAE=0.093)
- Shared-specific, Adaptive weightsはいずれも改善に寄与せず
- Anchor (nn≤10) のMAE≈0はnoiseless linearデータの人工的優位

### 3.2 全ゲノム検証（検証シード）

有望手法を1.2M features × M=20 × 5 repeats (validation seeds 5000–9000)で検証:

**⚠️ 注意 (Round 4 監査で判明):** 以下の THUNDER_R は `nrun=1` で実行されている。thundeR のデフォルトは `itter=200` (= 200回の独立リスタート) であり、`nrun=1` は THUNDER の性能を大幅に過小評価している可能性がある。公正な比較は Round 4 で実施する。

| Method | MAE (mean±std) | Pearson r | Time(s) | vs THUNDER R |
|---|---|---|---|---|
| **THUNDER_R** (nrun=1) | **0.036±0.008** | **0.982** | 1323 | — |
| **FS_ent+KL_30%** | **0.040±0.014** | **0.970** | 85 | MAE +13%, **15.6倍高速** |
| FS_ent+KL_15% | 0.047±0.015 | 0.979 | 76 | MAE +32% |
| THUNDER_py | 0.054±0.025 | 0.942 | 147 | MAE +53% |
| RIPHAMMER | 0.081±0.007 | 0.841 | 59 | MAE +128% |
| KL_multiband | 0.085±0.009 | 0.819 | 58 | MAE +139% |
| StdNMF | 0.108±0.025 | 0.765 | 67 | MAE +204% |

**主要な結論:**
- FS_ent+KL_30%はTHUNDER_Rに肉薄（MAE差0.004）しつつ、**15.6倍高速**
- RIPHAMMERからの改善は**51%** (0.081→0.040)
- THUNDER_Rの標準偏差が小さく安定性が高いが、FS_ent+KL_30%もr=0.970で実用的

### 3.3 ロバストネステスト（chr19）

**α依存性:**
| α | FS_ent+KL_30% | THUNDER_py | RIPHAMMER |
|---|---|---|---|
| 0.5 | 0.037 | 0.032 | 0.108 |
| 1.0 | 0.039 | 0.046 | 0.103 |
| 2.0 | 0.057 | 0.061 | 0.082 |
| 5.0 | 0.070 | 0.056 | 0.067 |

- α≤2.0ではFS_ent+KLがTHUNDERと同等以上
- α=5.0（高集中）ではTHUNDERがやや優位

**Poissonノイズ:**
- 全手法がdepth=1.0で大幅劣化（MAE>0.25）
- depth=100でもMAE>0.2
- **ノイズ条件では手法間差異より全体的な劣化が支配的**

**稀少細胞型 (<5%):**
- THUNDER_py=0.094, FS_ent+KL=0.113
- 稀少型検出ではTHUNDERがやや優位

**K不一致:**
- K=3（過小推定）: 全手法MAE≈0.10、差異小
- K=5（過大推定）: FS_ent+KL_30%=0.050, THUNDER_py=0.052

## 4. THUNDER成功の解剖

THUNDERの性能はエントロピーベースの特徴量選択 + KL divergence NMFの組み合わせに依存。

**ablation:**
- KL NMF without FS: MAE=0.101（効果なし）
- FS + Frobenius NMF: MAE=0.079（部分的改善）
- FS + KL NMF: MAE=0.039（完全な改善）
- Random FS + KL: MAE=0.105（FSが重要）
- High-var FS + KL: MAE=0.132（エントロピーFS特異的）

**結論:** THUNDERの核心はKim & Parkエントロピースコアによる特徴量選択とKL NMFの相乗効果。

## 5. 提案手法: Distance-Aware Feature-Selected KL NMF (DAFS-KL)

### 5.1 アルゴリズム

1. **Stage 1**: 全特徴量でFrobenius NMF (multiband mode)
2. **Feature Selection**: バンドごとにKim & Parkエントロピースコアを計算、上位30%を選択
3. **Stage 2**: 選択特徴量でKL divergence NMF

### 5.2 THUNDERとの違い

| | THUNDER | DAFS-KL (提案) |
|---|---|---|
| Stage 1 | Brunet KL NMF | Frobenius multiband NMF |
| Feature selection | median+3MAD (intra), mean+3SD (inter) | 上位30% per band |
| Stage 2 | Brunet KL NMF | sklearn KL NMF |
| Distance awareness | なし | Band-aware FS scope |
| 実行時間 (1.2M features) | ~1480s | ~110s |

### 5.3 RIPHAMMERへの統合案

- `TwoStageNMF` クラスとしてRIPHAMMERパッケージに追加
- `riphammer.TwoStageNMF(mode="dafs_kl", fs_fraction=0.30)`

## 6. 未実施・今後の課題

- [ ] 最終テストシード（10000–19000）での検証
- [ ] mTECデータでの実行
- [ ] RIPHAMMERパッケージへの正式統合
- [ ] Contact reconstruction (||X - WH||) 評価の追加

## 7. ファイル一覧

```
src/experimental/
  evaluation.py         -- 共通評価ユーティリティ
  beta_nmf.py           -- β-divergence multiband NMF
  feature_selection.py  -- 7種の特徴量選択手法
  anchor_nmf.py         -- Anchor/SPA推定
  shared_specific_nmf.py -- Background subtraction NMF
  weighted_band_nmf.py  -- Adaptive band weighting
  hybrid_nmf.py         -- TwoStageNMF, HybridNMF
  thunder_reimpl.py     -- THUNDER Python再実装
  test_implementations.py -- Unit tests

src/
  round3_fast_screening.py    -- chr19スクリーニング
  round3_fullgenome_validation.py -- 全ゲノム検証
  round3_robustness.py        -- ロバストネステスト
  round3_plots.py             -- プロット生成

results/round3/
  screening_chr19.csv         -- スクリーニング結果
  fullgenome_validation.csv   -- 全ゲノム検証結果
  robustness_results.csv      -- ロバストネス結果

plot/round3/
  screening_chr19_summary.pdf
  fullgenome_validation.pdf
  robustness_comparison.pdf
  method_comparison_table.pdf
```

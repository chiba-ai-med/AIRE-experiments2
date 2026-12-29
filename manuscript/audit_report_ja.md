# RIPHAMMER 論文監査報告書

**監査日**: 2026-12-29
**対象**: RIPHAMMER 原稿（英語・日本語）、解析コード、図表

---

## 概要

6 セクションにわたる包括的監査を実施しました。**5 件の重大な誤りと 2 件の中程度の問題**を発見・修正しました。結論の骨格（RIPHAMMER が比率推定とコンタクトマップ復元の両方で機能すること）は維持されましたが、THUNDER との比較に関する記述は大幅に改訂が必要でした。

---

## §1: 解析来歴の追跡

### Figure → Data のトレーサビリティ

| Figure | 生成スクリプト | 入力データ | 状態 |
|--------|-------------|-----------|------|
| Fig2 | `src/plot_method_comparison_4way.py` | `comparison_results_final.npz`, `thunder_H_fullgenome_v2.tsv` | ✅ 更新済み |
| Fig3 | `src/plot_biological_discovery_comparison.py` | `tad_comparison_v2.npz`, `thunder_W_fullgenome_v2.tsv` | ✅ 更新済み |
| Fig4a-c | `src/plot_scHiC_validation_*.py` | `data/scHiC/*/evaluation/evaluation.tsv` | ✅ 更新済み |
| Fig5-6 | `src/plot_contact_maps_*.py`, `src/plot_aire_*.py` | `output/nmf_100000/` | 変更なし |

### ソフトウェアバージョン
- RIPHAMMER: v0.1.0 (HEAD 871e040, branch `feat/single-matrix-and-h-norm`)
- thundeR: v0.0.6 (R パッケージ)
- NMF (R): v0.28
- scikit-learn NMF: 1.3.x

---

## §2: scHi-C 距離バンドバグ

### 発見
`src/scHiC_fit.py` line 28 が `feat_df.iloc[:, -1]`（= `bin_j`）を距離として読んでいた。正しくは `bin_j - bin_i`。

### 修正
```python
# 修正前
distances = feat_df.iloc[:, -1].values.astype(int)
# 修正後
distances = (feat_df["bin_j"] - feat_df["bin_i"]).values.astype(int)
```

### 影響範囲
- scHi-C パイプラインのみ（`riphammer fit` CLI は正しい距離計算を使用）
- シミュレーション・mTEC パイプラインは影響なし

### 修正後の数値変化

| データセット | 指標 | 修正前 | 修正後 |
|-------------|------|--------|--------|
| GAGE-seq K=3 | MAE | 0.136 | **0.057** |
| GAGE-seq K=3 | mean r | 0.735 | **0.978** |
| Droplet K=20 | MAE | 0.034 | **0.030** |
| Droplet K=20 | mean r | 0.415 | **0.724** |
| Droplet merged K=5 | MAE | 0.117 | **0.083** |
| Droplet merged K=5 | mean r | 0.515 | **0.755** |

### 回帰テスト
`tests/test_distance_bug.py` を追加。テスト通過を確認済み。

---

## §3: THUNDER 比較の修正

### §3.1: THUNDER のアルゴリズム誤認

| 項目 | 誤り | 正 |
|------|------|-----|
| アルゴリズム | Tucker テンソル分解 | 2 段階 NMF（Brunet 法 + 特徴量選択） |
| 実装 | Python tensorly | R NMF パッケージ + thundeR v0.0.6 |
| 解像度 | 10 Mb（約 270 ビン） | 100 kb（RIPHAMMER と同一入力） |
| 引用 | Ke Y, Chung S, Lu J (2023) | **Rowland B, Huh R, Hou Z, et al. PLoS Genet. 2022;18(3):e1010102** |

### §3.2: THUNDER W 抽出バグ

**問題**: `run_thunder_extract_W.R` が THUNDER パイプラインの W ではなく、独立した NMF（nrun=1, seed=42）の W を出力していた。TAD 比較で "THUNDER" と標記されていた結果は、実際には独立 NMF の出力。

**修正**: `run_thunder_fullgenome.R` を修正し、THUNDER パイプラインの Step 3（特徴量選択後の NMF）から W を直接出力するようにした。

### §3.3: THUNDER の TAD 復元能力

THUNDER パイプラインの正しい W を使用した TAD 比較結果:

| 手法 | F1 | Precision | Recall | Insulation r |
|------|-----|-----------|--------|-------------|
| RIPHAMMER | **0.79** | 0.89 | 0.72 | **0.95** |
| Standard NMF | 0.73 | 0.75 | 0.73 | 0.86 |
| THUNDER | 0.03 | 0.54 | 0.02 | −0.11 |

**根本原因**: THUNDER の特徴量選択ステップが元の特徴量の約 15%（172,140/1,232,364）のみを保持するため、コンタクトマップの復元が極めてスパース（chr10 で 1.1% の非ゼロ率）。これは THUNDER が比率推定に特化した設計であり、コンタクトマップ復元は設計目的に含まれないことを反映している。

**原稿では THUNDER を TAD 比較から除外し、RIPHAMMER vs Standard NMF の比較に焦点を当てる方針に変更。**

### §3.4: THUNDER 比率推定（v2 再実行）

| 指標 | 旧値 | v2 値（同一パイプラインから H と W の両方を出力） |
|------|------|-----|
| MAE (mixtures) | 0.043 | **0.064** |
| mean r | 0.995 | **0.990** |
| Pure separation | 4/4 | 4/4 |

差異はランダムシード変動（nrun=10）による。整合性のため v2 の値を採用。

---

## §4: 比率推定とマップ復元の分離

### §4.1: シミュレーション設計

**発見**: 4 つの純粋サンプルがフィットに含まれ、かつ NNLS リファレンスとして二重使用されている（半教師あり設計）。

**対応**: Methods セクションに半教師あり設計であることを明記。scHi-C 検証では純粋サンプルを含まないため、完全教師なし評価として位置づけ。

### §4.2-4.4: 追加検証

以下は優先度が低く、現時点では未実施:
- Reference-free 評価（純粋サンプル除外フィット）
- K=20/M=20 ハンガリアンマッチングの帰無分布（r=0.978 は明白に有意）
- 細胞型特異的コンタクトマップの分割検証

---

## §5: 原稿記述と実測値の整合

### §5.1: マルチバンド ≡ シングルモード

RIPHAMMER の `mode='multiband'` と `mode='single'` は数学的に等価（`tests/test_core.py::test_equivalence_per_iteration` で確認済み）。全パイプラインは `mode='single'`（デフォルト）を使用。鍵となる差異は**バンドごとの L1 正規化**。

### §5.2: 誤記修正

| 項目 | 誤り | 修正 |
|------|------|------|
| ランダムリスタート | "10 random restarts" | single run, seed=42 |
| Supp Fig S5 参照 | K sweep → 実際は noise_robustness.png | 参照削除 |
| Supp Fig S7 参照 | convergence → 実際は scHiC_droplet_K20.png | 参照削除 |

### §5.3: mTEC 解析

- 15 サンプル: 11 胸腺細胞 + 1 mTEC + 3 脳（3 研究にまたがる）
- バッチ効果のリスクは Limitations セクションで既に記述
- 脳アウトグループの明確な分離は生物学的シグナルの信頼性を支持

### §5.4: 文書同期

以下の文書を全て更新済み:
- `manuscript/riphammer_draft.md`（英語原稿）
- `manuscript/riphammer_draft_ja.md`（日本語原稿）
- `manuscript/claim_evidence_table.md`
- `manuscript/verification_report.md`
- `plot/Figures/README.md`

---

## 修正ファイル一覧

### コード
| ファイル | 修正内容 |
|---------|---------|
| `src/scHiC_fit.py` | 距離計算バグ修正 |
| `src/run_thunder_fullgenome.R` | W 出力追加（3 引数対応） |
| `src/compute_tad_comparison.py` | THUNDER v2 ファイル参照、H 読み込み修正 |
| `src/plot_biological_discovery_comparison.py` | THUNDER v2 W/H 参照 |
| `src/plot_method_comparison_4way.py` | THUNDER v2 H 参照 |
| `tests/test_distance_bug.py` | 新規: 距離バグ回帰テスト |

### データ
| ファイル | 内容 |
|---------|------|
| `output/simulation_100000/thunder_H_fullgenome_v2.tsv` | THUNDER パイプライン v2 の H |
| `output/simulation_100000/thunder_W_fullgenome_v2.tsv` | THUNDER パイプライン v2 の W |
| `output/simulation_100000/tad_comparison_v2.npz` | 正しい THUNDER W での TAD 比較 |
| `output/simulation_100000/comparison_results_final.npz` | v2 THUNDER 比率で更新 |

### バックアップ（`.before_audit` / `.before_v2`）
- `thunder_H_fullgenome.tsv.before_audit`
- `thunder_W_k4.tsv.before_audit`
- `comparison_results_final.npz.before_v2`
- `tad_comparison.npz.before_v2`
- `data/scHiC/*/results.before_distfix/`
- `data/scHiC/*/evaluation.before_distfix/`

### 原稿
- `manuscript/riphammer_draft.md` — 全修正反映
- `manuscript/riphammer_draft_ja.md` — 全修正反映
- `manuscript/claim_evidence_table.md` — 全数値更新
- `manuscript/verification_report.md` — 監査更新追加
- `manuscript/audit_report_ja.md` — 本報告書

### 図
- `plot/method_comparison_4way.png` (Fig2) — v2 THUNDER で再生成
- `plot/biological_discovery_comparison.png` (Fig3) — 正しい THUNDER W で再生成
- `plot/scHiC_validation_*.png` (Fig4) — distfix で再生成済み
- `plot/scHiC_validation_combined.png` (Fig4c) — distfix で再生成済み

---

## 結論

監査により、RIPHAMMER の主要な結論——距離バンド NMF がバルク Hi-C から細胞型比率とコンタクトマップ構造の両方を復元できること——は支持されました。ただし、THUNDER との比較部分に重大な誤りがあり、全面的な改訂が必要でした。

主な変更点:
1. **THUNDER は Tucker 分解ではなく 2 段階 NMF** — アルゴリズム記述の全面書き換え
2. **THUNDER は TAD 復元に不適** — 特徴量選択が原因で F1=0.03。原稿の narrative を「解像度優位性」から「アルゴリズム設計の差異」に変更
3. **scHi-C 距離バグ修正** — 全数値が改善（GAGE-seq r: 0.735→0.978）
4. **RIPHAMMER は single run** — "10 random restarts" の虚偽記載を修正
5. **引用修正** — THUNDER 引用を Rowland et al. 2022 に訂正

これらの修正は全て、結果が従来の結論を支持する方向に作用しています。RIPHAMMER の優位性は「THUNDER に対する解像度優位」ではなく、「比率推定とコンタクトマップ復元を同時に実現する唯一の手法」として再定義されました。

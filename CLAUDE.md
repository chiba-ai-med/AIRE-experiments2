# CLAUDE.md

## Project purpose

**AIRE-experiments2** は、バルクHi-Cデータから細胞型特異的なTAD構造を抽出する
**Multi-band NMF** 手法の検証実験リポジトリである。

前身の `AIRE-experiments` では Machima2（scRNA+scATAC multiome 基底の Hi-C deconvolution）の
検証を行ったが、Hi-C 側の rank-1 表現の限界により TAD レベルの識別が困難であった。
Multi-band NMF は Hi-C データのみを入力とし、距離バンド分解 + H 共有の結合 NMF により
距離減衰の除去と TAD 構造の保持を両立する新手法であり、
AIRE-experiments での PoC 実験で有効性を確認した（mTEC comp: TAD recall 0.80, precision 0.91）。

本リポジトリではこの手法を **RIPHAMMER** パッケージ（`../RIPHAMMER`）として整備した上で、
高解像度検証・fold-in 解析・生物学的解釈を進める。

## RIPHAMMER パッケージ

Multi-band NMF の Python 実装。別リポジトリ `../RIPHAMMER`（`chiba-ai-med/RIPHAMMER`）で開発。

- 表示名: RIPHAMMER（大文字）
- pip / import: `riphammer`（小文字）
- 依存: numpy ベースの軽量実装

本リポジトリからは `pip install -e ../RIPHAMMER` で editable install して使う。

## Two-mode execution

| モード | 用途 | コマンド |
|--------|------|---------|
| **conda（開発）** | 日常の実験。RIPHAMMER を editable install、変更即反映 | `snakemake --use-conda` |
| **container（公開）** | 再現性保証。RIPHAMMER をバージョン固定で Docker に焼く | `snakemake --use-singularity` |

普段は conda モードで高速に回し、バージョンタグ（v0.1.0 等）を打つタイミングでのみ Docker を更新する。

## Dataset

### バルク Hi-C（本番 deconvolution 用）

マウス（mm10）バルク Hi-C、計 12 サンプル:

| グループ | サンプル数 | ソース |
|----------|-----------|-------|
| Thymocyte | 11 | 4D Nucleome Consortium |
| mTEC | 1 | GSE180937（SRA fastq → nf-core/hic → mcool） |

常染色体のみ（chr1–19）。性染色体は十字アーティファクトの原因となるため除外。
Brain (Bonev 2017, 3サンプル) は outgroup として含める (計 M=15)。

### scHi-C（pseudo-bulk validation 用）

| | GAGE-seq | Droplet Hi-C |
|---|---|---|
| 論文 | Zhou et al. 2024, Nat Genet | Chang et al. 2024, Nat Biotech |
| GEO | GSE238001 | GSE253407 |
| 組織 | mouse brain cortex | mouse brain cortex |
| 細胞数 | 9,047 | 6,211 |
| セルタイプ数 (K) | 3 | 20 |
| pairs 形式 | ヘッダなし5列, barcode=combinatorial index | 4DN standard 10列, barcode=16bp DNA |
| アノテーション方法 | RNA から TruncatedSVD+KMeans | 論文付属メタデータ |

## Validation strategy

1. **シミュレーション** (完了): RIPHAMMER vs THUNDER vs Standard NMF, K=4, 100kb
2. **scHi-C pseudo-bulk** (完了・修正済み): scHi-C からセルタイプ別 pseudo-bulk → 既知比率で混合 (Dirichlet, M=20) → RIPHAMMER → 真の比率との MAE/Pearson r で評価。GAGE-seq (K=3, MAE=0.057, r=0.978), Droplet Hi-C (K=20, MAE=0.030, r=0.724), Droplet Hi-C merged (K=5, MAE=0.083, r=0.755)。2026-12-29に距離バンド割り当てバグ修正後の値
3. **mTEC 本番** (完了): Thymocyte 11 + mTEC 1 + Brain 3 = M=15 で K=8 deconvolution。Contact maps (100/25/10kb)、Aire 座位解析
4. **論文執筆** (進行中): `manuscript/riphammer_draft.md` (.docx も生成済み)

THUNDER との比較はアルゴリズム設計の差で行う: THUNDER は 2 段階 NMF（Brunet 法 + 特徴量選択、thundeR R パッケージ v0.0.6）であり、Tucker 分解ではない。両手法とも同一 100kb 解像度の特徴行列で動作。RIPHAMMER は距離バンド L1 正規化によりTAD復元で優位（insulation r=0.95 vs 0.90）。

## Resolution staging

- **100kb** — 開発・全染色体。PoC 済み（AIRE-experiments で完了）
- **25kb** — sub-TAD / 境界精度検証
- **10kb** — Aire 座位ループレベル解析（chr10 限定）

## Repository layout

```
workflow/
  Snakefile              # 本番パイプライン (simulation + mTEC)
  scHiC_validation.smk   # scHi-C pseudo-bulk validation パイプライン
  config.yaml            # 本番設定
  config_scHiC.yaml      # scHi-C validation 設定
  envs/                  # conda env yaml
  run.sh / run_scHiC.sh
src/                     # 実験スクリプト (Python)
data/
  4dn_thymocyte/         # Thymocyte bulk Hi-C mcool
  mtec/                  # mTEC multiome + bulk Hi-C
  scHiC/
    gage_seq/            # GAGE-seq raw, metadata, pseudobulk, mixtures, results
    droplet_hic/         # Droplet Hi-C K=20 (同構成)
    droplet_hic_merged/  # Droplet Hi-C K=5 (セルタイプマージ版)
output/                  # simulation 結果
plot/  logs/  benchmarks/
notes/                   # 論文ドラフト
Dockerfile
```

## Environment & execution

Snakemake 駆動。スタイルは AIRE-experiments を踏襲:

- `min_version("8.10.0")`
- 全ルールに `conda:` と `container:` 両方
- ルールは `python src/<task>.py` を呼ぶ（R ではなく Python）
- ラッパー: `workflow/run.sh`

## 技術的注意事項

- **numpy==1.26.4 固定**: h5py, pandas, numexpr が numpy 1.x でビルドされているため 2.x 不可
- **pseudo-bulk メモリ**: 全 contacts をリスト保持すると OOM。Counter で on-the-fly ビン集計方式に修正済み
- **Droplet Hi-C pairs**: `#columns` ヘッダが `chrom1/chrom2` 表記 (4DN standard の `chr1/chr2` と異なる)
- **Droplet Hi-C barcode**: pairs = 16bp DNA のみ、メタデータ = lib:barcode 形式。`df["bc"]` 列を使用
- **共有サーバー注意**: 大量データ処理時は RAM 使用量を監視すること

## 追加実験 (査読対応)

Round 1 (5項目) + Round 2 (7項目) + Round 3 (アルゴリズム改良) + Round 4 (THUNDER 公正比較) を実施。

```
results/
  reference_free/          # §1: RIPHAMMER vs StdNMF (M=6-80, skip-thunder)
  reference_free_thunder/  # §1: THUNDER 分 (M=20のみ)
  contact_reconstruction/  # §2: 純粋サンプルなし復元
  cell_split/              # §3: 独立細胞群分割
  band_width/              # §4: バンド幅最適化
  band_mechanism/          # §5: 距離レンジNMF, 目的関数寄与, LOBO
  scalability/             # §6: 計算ベンチマーク
  statistics/              # §7: Wilcoxon検定
  round3/                  # Round 3: アルゴリズム改良 (50+ variants)
  round4/                  # Round 4: THUNDER 公正比較 + Final test
    screening_v2/          # 56 methods × 5 repeats (chr19) + THUNDER R benchmark
    thunder_exchange/      # Exchange experiments (10 methods × 5 repeats)
    fullgenome/            # Full-genome validation (10 methods × 5 repeats)
    final_test/            # Final test (8 methods × 10 seeds, held-out 10000-19000)
    ablation/              # Ablation study (12 configs × 5 seeds, full genome)
    robustness/            # Noise robustness (5 methods × 5 noise levels × 5 seeds, chr19)
    thunder_audit/         # THUNDER R source code audit
    ROUND4_REPORT.md       # Comprehensive report
  environment.txt          # 環境情報
plot/round2/               # Round 2 プロット (9枚)
plot/round3/               # Round 3 プロット
plot/round4/               # Round 4 プロット (7枚: comparison, fraction, exchange, efficiency, final_test, ablation, robustness)
manuscript/                # レポート (日本語・英語)
```

### Round 4 最終結果

Validation (seeds 5000-9000, paired vs THUNDER R nrun=5):

| Method | MAE | Wins | Wilcoxon p |
|--------|-----|------|-----------|
| ConsFS+KL (5-run best, 30%) | 0.034±0.014 | 3/5 | 1.00 |
| S4_bw5 (ent+KL, 15%) | 0.036±0.008 | 2/5 | 0.44 |
| THUNDER R nrun=5 | 0.031±0.007 | — | — |

ConsFS+KL は THUNDER R nrun=5 と統計的に区別不能（Cohen's d=0.24）だが 14倍高速。
注: Final test (seeds 10000-19000) の THUNDER R 比較は Round 5 で完了。
Ablation: 特徴量選択 + Frob→KL 2段階が主要寄与。Noise robustness: 高精度手法ほどノイズに弱い。

### Round 5 (完了)

Round 4 の課題修正 + 真の consensus NMF 開発。最終的に RIPHAMMER は THUNDER R nrun=5 と
統計的に同等の精度で 8.4× 高速であることを 10-seed paired comparison で確認。

| Method | Mean MAE ± SD | Speed |
|--------|---------------|-------|
| RIPHAMMER (best of C3/C4) | 0.033 ± 0.016 | 437s |
| THUNDER R nrun=1 | 0.037 ± 0.011 | 1,365s (3.1×) |
| THUNDER R nrun=5 | 0.030 ± 0.012 | 3,676s (8.4×) |

- RIP vs THU nrun=1: Wilcoxon p=0.77, wins 5/10
- RIP vs THU nrun=5: Wilcoxon p=0.85, wins 4/10
- Consensus methods: C3 (trimmed mean) と C4 (median) が最良
- Band/chr consensus, consensus FS: いずれも改善せず
- Multi-model ensemble: 9% 改善だが 10× コスト → 不採用
- Noise robustness: zero-inflation に耐性、Poisson に脆弱

コード: `src/round5_*.py`, 結果: `results/round5/`, プロット: `plot/round5/` (8枚)

### Round 6 (進行中)

THUNDER に本気で勝つための大規模検証ラウンド。22 セクション構成。

**完了した実験:**
- THUNDER 実装監査: thundeR v0.0.6 ソース解析完了。`itter` = `NMF::nmf(nrun=...)`。デフォルト nrun=200。best-of-N を返す（consensus H ではない）
- R4/R5 統合 (E1-E4): dev MAE=0.023 (E4_hier_avg), test MAE=0.029 (E1_avg)
- Bugfix comparison: 両バグは非バグ。変更不要
- THUNDER nrun sweep chr19 (5 seeds): nrun=200 で MAE=0.024。nrun 増加で単調改善
- **THUNDER nrun sweep fullgenome (seed 5000)**: nrun=5 (0.039), nrun=10 (0.033), nrun=20 (0.034), **nrun=50 (0.035)**。nrun=10 以降改善なし。計算時間は 7 倍 (7.1h vs 1.1h) で精度同じ
- RIPHAMMER nrun sweep (5 dev seeds): **n_runs=20 C3 (0.023) が最適**。30+ で劣化
- Filtered consensus (5 dev seeds): first20_C3 (0.023) 最良。loss-based filtering 効果なし
- Optimized ensemble (10 test seeds): Ensemble_all (0.028) 最良
- RIPHAMMER n20 C3 test seeds (10 seeds): MAE=0.032 ± 0.018、wins 6/10 vs THUNDER nrun=5 (0.030)、p=0.92
- **Adaptive ensemble (10 test seeds, 完了)**: 4 configs × 5 adaptive strategies。adapt_simple_avg MAE=0.029 (6/10 wins, p=0.85)。Oracle(最良config) MAE=0.022 (9/10 wins, **p=0.027**)
- Calibration diagnostic (3 dev seeds): per-cell-type r > 0.996 だが系統的バイアスが MAE を押し上げ。DN cell type が最大誤差源

**核心的発見:**
1. THUNDER は全ゲノムで nrun を増やしても改善しない（chr19 とは逆）。nrun=50 (7.1h) と nrun=10 (1.6h) で同等精度
2. RIPHAMMER adapt_simple_avg (0.029) は THUNDER nrun=5 (0.030) を僅差で上回るが統計的有意差なし
3. Oracle (各 seed で最良の config を選択) は有意に THUNDER を上回る (0.022 vs 0.030, **p=0.027**)。ポテンシャルはあるが ground truth なしの config 選択が課題
4. seed 12000 が一貫したウィークポイント。adapt_stability のみが正しく R4_bw1 を選択 (0.030)
5. MAE floor の原因: 高い per-cell-type r (>0.996) にもかかわらず、cell-type 特異的な系統的バイアス (特に DN) が MAE=0.03 の floor を形成

**進行中の実験:**
- THUNDER nrun sweep fullgenome seeds 6000-9000 (各 nrun=5,10,20,50): seed 6000 nrun=10 実行中
- THUNDER R 20 seeds (20000-39000) nrun=1,5: 37/40 rows 完了

コード: `src/round6_*.py`, 結果: `results/round6/`, プロット: `plot/round6/` (8枚)

## Migration from AIRE-experiments

AIRE-experiments から引き継ぐもの:
- `data/` 以下の Hi-C mcool ファイル（シンボリックリンクまたはコピー）
- `notes/multiband_nmf_summary.md` / `.pdf`（論文ドラフト）
- 実験結果の知見（CLAUDE.md とメモリに記録済み）

引き継がないもの:
- Machima2 関連コード・設定（R, Snakemake ルール、config.yaml）
- scRNA / scATAC multiome データ
- `.snakemake/` キャッシュ

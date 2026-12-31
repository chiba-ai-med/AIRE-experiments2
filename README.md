# AIRE-experiments2

RIPHAMMER (Multi-band NMF for Hi-C deconvolution) の検証実験リポジトリ。  
論文ターゲット: BMC Genome Biology

## 検証の全体像

| 検証 | 目的 | 状態 |
|---|---|---|
| シミュレーション | RIPHAMMER vs THUNDER vs Standard NMF の比較 | 完了 (`plot/` に19枚) |
| scHi-C pseudo-bulk | 実データでの RIPHAMMER 精度検証 | 完了 (3条件) |
| mTEC 本番 | 生物学的発見 (ground truth なし) | 完了 (K=8, M=15, 100/25/10kb) |
| 論文執筆 | Genome Biology Research 投稿 | 進行中 (`manuscript/riphammer_draft.md`) |

## scHi-C Pseudo-bulk Validation

### 概要

scHi-C データからセルタイプ別に pseudo-bulk contact matrix を作り、  
**既知の比率で混合 → RIPHAMMER で deconvolution → 真の比率との一致を評価**  
という流れで精度を検証する。

### データセット

| | GAGE-seq | Droplet Hi-C |
|---|---|---|
| 論文 | Zhou et al. 2024, Nat Genet | Chang et al. 2024, Nat Biotech |
| GEO | GSE238001 | GSE253407 |
| 生物種・組織 | mouse brain cortex | mouse brain cortex |
| 技術 | sci-Hi-C + scRNA co-assay | droplet microfluidics scHi-C |
| 細胞数 | 9,047 | 6,211 |
| セルタイプ数 (K) | 3 (Excitatory/Inhibitory/Oligodendrocyte) | 20 |
| raw pairs | 3ファイル 計15GB | 2ファイル 計43GB |
| バーコード形式 | combinatorial index (例: A1,A1) | 16bp DNA barcode |
| pairs format | ヘッダなし 5列 (chr pos chr pos barcode) | 4DN standard 10列 (#columns ヘッダ付き) |

### パイプライン (各データセットで共通)

```
1. raw pairs ダウンロード (GEO FTP)
2. メタデータ準備 (セルタイプアノテーション)
     - GAGE-seq: RNA component から TruncatedSVD + KMeans でクラスタリング
     - Droplet Hi-C: 論文付属メタデータ (cell_metadata.xls)
3. pseudo-bulk 生成 (scHiC_pseudobulk.py)
     pairs をセルタイプ別に集約 → per-celltype .mcool
4. synthetic mixtures 作成 (scHiC_create_mixtures.py)
     Dirichlet(α=1) で M=20 の混合比をサンプリング → 擬似 bulk Hi-C
5. vectorize (scHiC_vectorize_mixtures.py)
     mcool → distance-band 特徴量行列
6. RIPHAMMER fit (scHiC_fit.py)
     MultibandNMF (K=セルタイプ数, mode=single)
7. evaluate (scHiC_evaluate.py)
     Hungarian algorithm でコンポーネント-セルタイプ対応を決定 → MAE, Pearson r
8. plot (plot_scHiC_validation.py, plot_scHiC_validation_combined.py)
```

### 解像度

- **100kb** を使用 (CLAUDE.md の方針に準拠)
- scHi-C はスパースなので 25kb 以下は pseudo-bulk でも密度不足のリスクあり
- 競合手法 THUNDER (Rowland et al. 2022, thundeR v0.0.6) は 2 段階 NMF (Brunet 法 + 特徴量選択)。
  本研究では RIPHAMMER と同一の 100kb 特徴行列で実行。
  RIPHAMMER の距離バンド L1 正規化が insulation スコア相関 (r=0.95 vs 0.90) で優位。

### 結果

| データセット | K | M | MAE | Mean Pearson r | 備考 |
|---|---|---|---|---|---|
| GAGE-seq | 3 | 20 | 0.057 | **0.978** | 主要検証。3セルタイプ全てで高い相関 (>0.94) |
| Droplet Hi-C | 20 | 20 | 0.030 | **0.724** | K=M でも大半のタイプで正の相関。Pure sep 7/20 |
| Droplet Hi-C (merged) | 5 | 20 | 0.083 | **0.755** | GL/GA/glia にマージ。K<M で改善 |

プロット: `plot/scHiC_validation_{gage_seq,droplet_hic,droplet_hic_merged,combined}.png`

### 評価指標

- **MAE**: 推定比率と真の比率の平均絶対誤差
- **Per-cell-type Pearson r**: セルタイプごとに M=20 mixtures の (真, 推定) の相関。得意・不得意の確認用
- **Pure separation**: 各セルタイプについて「最大比率のサンプル群で正しく最大と推定されたか」

NMF は出力の順番が不定なので、Hungarian algorithm (O(K³)) で最適対応を決めてから評価する。

### Droplet Hi-C merged のセルタイプマッピング

| マージ後 | 元のセルタイプ |
|---|---|
| Excitatory | CLAGL, CTGL, ITL23GL, ITL45GL, ITL5GL, ITL6GL, NPGL, OBGL, PTGL |
| Inhibitory | D12MSN, OBGA, PVGA, SSTGA, STRGA, VIPGA |
| Astrocyte | ASC |
| Oligo | OGC, OPC |
| Other_glia | MGL, VLMC |

### ディレクトリ構成

```
data/scHiC/
  gage_seq/
    raw/              # .pairs.gz (3ファイル)
    metadata/         # cell_annotations.tsv, pairs_format.json
    pseudobulk/       # per-celltype .mcool + summary.tsv
    mixtures/         # synthetic bulk .mcool + fractions.tsv
    results/          # RIPHAMMER output (H.tsv, W.tsv, meta.json)
    evaluation/       # evaluation.tsv
  droplet_hic/
    raw/              # .pairs.gz (2ファイル)
    metadata/         # cell_annotations.tsv, pairs_format.json, cell_metadata.xls
    pseudobulk/       # (同上)
    mixtures/
    results/
    evaluation/
  droplet_hic_merged/
    merge_map.json    # セルタイプマージ定義
    pseudobulk/       # マージ後 pseudo-bulk (K=5)
    mixtures/
    results/
    evaluation/
```

## シミュレーションベンチマーク (完了)

`output/simulation_100000/` にシミュレーション結果。  
RIPHAMMER vs THUNDER vs Standard NMF を K=4, 100kb 解像度で比較。  
`plot/` に19枚のプロット。

## mTEC 本番 (config.yaml)

- Multiome reference: `data/mtec/reference/` (cellranger-arc output)
- Bulk Hi-C: `data/mtec/processed/mtec_hic.mcool` (SRP330308 fastq から再構築が必要)
- Thymocyte bulk Hi-C: 11 サンプル (`data/4dn_thymocyte/`)
- 合計 M=12 サンプルで RIPHAMMER を実行予定

## 追加実験 (Round 1 + Round 2 + Round 3)

査読対応の追加実験。結果は `results/` と `plot/` に保存。

### Round 1 (5項目、完了)

1. **Permutation test** — Hungarian matching の有意性検証
2. **THUNDER 条件統一** — 3評価モード (Native/Common norm/Common NNLS)
3. **Reference-free 比較** — M=6-40 × α=0.5-5.0 × 10反復
4. **Band-wise L1 ablation** — 8種の正規化戦略比較
5. **Split-half contact map recovery** — Poisson splitting による再現性検証

詳細は `manuscript/additional_experiments_report_ja.md` を参照。

### Round 2 (7項目、完了)

| # | 実験 | 結果ファイル | 状態 |
|---|---|---|---|
| §1 | Reference-free RIPHAMMER vs THUNDER vs StdNMF (M=6-80) | `results/reference_free/` | 完了 |
| §2 | 純粋サンプルなし contact map 復元 | `results/contact_reconstruction/` | 完了 |
| §3 | 独立細胞群分割 (プレートベース) | `results/cell_split/` | 完了 |
| §4 | バンド幅最適化 (linear/log/equal-count) | `results/band_width/` | 完了 |
| §5 | バンド正規化の機構解析 (距離レンジNMF/LOBO) | `results/band_mechanism/` | 完了 |
| §6 | 計算ベンチマーク (THUNDER 含む) | `results/scalability/` | 完了 |
| §7 | 統計監査 (Wilcoxon p値修正) | `results/statistics/` | 完了 |

プロット: `plot/round2/` に9枚。

### Round 3: アルゴリズム改良開発 (完了)

THUNDERの性能（MAE=0.033）を超えるためのアルゴリズム改良を体系的に探索。
5カテゴリ×50以上の手法バリアントを実装・テスト。

詳細は `manuscript/algorithm_development_round3_ja.md` を参照。
コード: `src/experimental/`, 結果: `results/round3/`, プロット: `plot/round3/`

### Round 4: THUNDER 公正比較 + Final test (完了)

Round 3 での THUNDER 比較が不公正 (nrun=1 で200回リスタートを無効化) であったことを修正。
THUNDER ソースコード監査 → chr19 スクリーニング → Exchange experiments → 全ゲノム検証 → Final test の6段階で実施。

**Final test 結果 (held-out seeds 10000-19000, 1.2M features, 10 repeats):**

| Rank | Method | MAE (mean±std) | r | Time(s) | p vs THUNDER |
|---|---|---|---|---|---|
| 1 | **ConsFS+KL (5-run best, 30%)** | **0.035±0.007** | **0.994** | 230 | **p=0.003** |
| 2 | FS_ent+KL (30%) | 0.038±0.017 | 0.987 | 46 | p=0.08 |
| 3 | S4_bw5 (ent+KL, 15%) | 0.054±0.018 | 0.985 | 30 | p=0.94 |
| 4 | THUNDER Python | 0.054±0.019 | 0.959 | 196 | — |
| 5 | RIPHAMMER baseline | 0.075±0.019 | 0.891 | 50 | p=0.04* |
| 6 | StdNMF | 0.129±0.013 | 0.620 | 44 | p=0.000*** |

- **ConsFS+KL が THUNDER を有意に上回る (paired t-test, p=0.003, Wilcoxon p=0.004)**
- **FS_ent+KL_30%** は単一実行で最も高精度 (p=0.08, 7/10 wins)
- S4_bw5 は THUNDER と同等精度で **6.5倍高速** (30s vs 196s)
- Validation では S4_bw5 が有意 (p=0.028) だが held-out seeds では有意でない — validation がやや楽観的

**追加実験:**
- Ablation study (全ゲノム): 特徴量選択と Frob→KL 2段階が最大の寄与
- Noise robustness (chr19): 高精度手法ほどノイズに弱い accuracy-robustness tradeoff
- THUNDER exchange experiments: Frob→KL 2段階構造が主要改善、distance-band は追加効果

詳細レポート: `results/round4/ROUND4_REPORT.md`
コード: `src/round4_*.py`, 結果: `results/round4/`, プロット: `plot/round4/` (7枚)

## 技術メモ

- **numpy==1.26.4 に固定**: h5py, pandas, numexpr が numpy 1.x でビルドされているため numpy 2.x 不可
- **pseudo-bulk のメモリ**: 全 contacts をリスト保持すると OOM する。Counter で on-the-fly ビン集計する方式に修正済み
- **Droplet Hi-C の #columns ヘッダ**: `chrom1/chrom2` 表記 (4DN standard の `chr1/chr2` と異なる)。inspect_pairs.py で両方対応
- **Droplet Hi-C バーコード**: pairs ファイルは 16bp DNA のみ、メタデータは lib:barcode 形式。`df["bc"]` 列を使用
- **RIPHAMMER パッケージ**: `/home/koki/dev/RIPHAMMER` (branch: `feat/single-matrix-and-h-norm`)

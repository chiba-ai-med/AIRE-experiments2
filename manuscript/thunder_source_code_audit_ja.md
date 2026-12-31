# THUNDER ソースコード監査レポート

## 1. 概要

本レポートは、thundeR R パッケージ (v0.0.6) のソースコードを精査し、Round 3 の Python 再実装 (`src/experimental/thunder_reimpl.py`) との差異を特定したものである。Round 4 の公平な比較実験に先立ち、全ての差異を文書化する。

**監査対象:**
- thundeR v0.0.6 (R パッケージ、`getAnywhere()` により全関数ソース取得)
- NMF v0.28 (`featureScore`, Brunet algorithm)
- Python 再実装: `src/experimental/thunder_reimpl.py`
- R 比較スクリプト: `src/run_thunder_generic.R`
- 論文: Rowland et al., PLoS Genetics 2022

---

## 2. thundeR パッケージ関数一覧

| 関数名 | 役割 |
|---|---|
| `run_thunder()` | メインエントリポイント。入力読込→ゼロ行除去→2段階NMF |
| `thunder_feature_selection()` | Stage 1: 初回NMF + 特徴選択 |
| `thunder_estimate_CTP()` | Stage 2: 選択特徴でのNMF |
| `nmf_fit()` | NMF::nmf のラッパー (Brunet法) |
| `mutate_basis_matrix()` | W行列にfeatureScore・std_devを付与 |
| `subset_init_nmf()` | 閾値による特徴選択フィルタ |
| `get_props()` | H行列の列正規化→転置で比率推定 |

---

## 3. 重大発見

### 3.1 nrun = リスタート回数 (反復回数ではない)

**thundeR の `nmf_fit()` ソースコード:**
```r
nmf_fit <- function(mixture, n_cell_types, itter = 200) {
  fit <- NMF::nmf(mixture, rank = n_cell_types, method = "brunet",
                   seed = "random", nrun = itter)
  return(fit)
}
```

**重大な問題:** `itter` パラメータは `NMF::nmf()` の `nrun` に渡されている。`nrun` は**独立なランダムリスタートの回数**であり、MU更新の反復回数ではない。

- **THUNDER デフォルト:** `itter = 200` → 200回の独立リスタート
- **各リスタート:** 最大2000回のMU反復 (NMFパッケージデフォルト `maxIter = 2000`)、connectivity-based stopping criterion で早期収束 (実測: 460反復程度で収束)
- **Round 3 での使用:** `nrun = 1` (1回のみ) → THUNDERの性能を大幅に過小評価

**影響:** Round 3 の THUNDER_R MAE = 0.03552 は nrun=1 の結果。nrun=200 では大幅に改善される可能性がある。ただし計算時間も200倍近くになる。

**実験計画:**
- nrun=1, 5, 10, 30, 50, 100, 200 での性能-時間トレードオフ測定
- 公平な比較のための適切な nrun 決定

### 3.2 Brunet NMF アルゴリズム詳細

NMF パッケージの Brunet 法は以下の特徴を持つ:

1. **目的関数:** KL divergence (not Frobenius)
2. **更新規則:** C言語実装の MU 更新 (`std.divergence.update.h`, `std.divergence.update.w`)
3. **eps clamping:** 10反復ごとに `max(W, eps)` で数値安定化
4. **停止基準:** connectivity matrix の安定性 (同一クラスタ割当の一致が連続する)
5. **maxIter:** 2000 (NMFパッケージデフォルト)
6. **nrun > 1:** 各リスタートの残差 (objective value) で最良解を選択

### 3.3 ゼロ行の前処理

**R (run_thunder):**
```r
.raw_mix %>% filter(rowSums(across(-c(1, 2))) > 0)
```
入力行列からゼロ行を**NMFの前に**除去。

**Python 再実装 (run_thunder_python):**
```python
nonzero = X_nn.sum(axis=1) > 0
X_work = X_nn[nonzero]
```
同等の処理を実装済み → **この点は一致**。

### 3.4 featureScore (Kim & Park) の実装差異

**R (NMF::featureScore):**
```r
s <- apply(object, 1, function(g) {
  g <- abs(g)
  p_i <- g / sum(g)
  crossprod(p_i, log2(p_i))
})
1 + s / log2(ncol(object))
```

特性:
- `sum(g) = 0` → `p_i = NaN` → `score = NaN` (R 特有の挙動)
- `g = c(1, 0)` → `p_i = c(1, 0)` → `0 * log2(0) = 0 * (-Inf) = NaN` → `score = NaN`
- NaN は比較演算で常に FALSE → 閾値フィルタから自動除外
- 実質的には、rowSums>0 フィルタ後にNMFを実行するため、W行列に厳密なゼロ要素は発生しない (MU更新は正の初期値を保存)。chr19実験で確認: 28,179行×4列=112,716要素中、ゼロ要素=0
- NaN問題は理論上存在するが、THUNDERパイプラインでは実質的に発生しない

**Python 再実装 (thunder_feature_score, 修正後):**
```python
# NaN propagation をRと一致させた
with np.errstate(divide='ignore', invalid='ignore'):
    log2P = np.log2(P)  # 0 -> -Inf
    plog2p = P * log2P  # 0*(-Inf) = NaN
entropy = np.sum(plog2p, axis=1)  # NaN propagates
scores = 1.0 + entropy / np.log2(K)
```

修正状況:
- R互換のNaN propagation実装済み → ゼロ列がある行はNaN→除外
- rowSums>0フィルタ後はゼロ行がないため、実質差異は最小
- **主要な差異はない** (修正後のPython版はR版と同等の挙動)

---

## 4. Python 再実装のバグ一覧

### 4.1 mad() の定数補正欠落 (重大)

**R:**
```r
mad(x) = 1.4826 * median(|x - median(x)|)
```
1.4826 は正規分布を仮定した一致性補正 (consistency constant)。

**Python 再実装 (line 65):**
```python
mad = np.median(np.abs(fs_intra - med))
```
1.4826 の乗算がない → MAD が過小 → 閾値 `median + 3*MAD` が低すぎ → **特徴選択が緩くなり、より多くの特徴が選択される**。

**影響:** intra-chromosomal 特徴の選択基準が R より緩い。

### 4.2 std() の自由度 (重大)

**R:**
```r
sd(x)  # ddof = 1 (sample standard deviation)
```

**Python 再実装 (lines 75, 78, 80):**
```python
std_dev = np.std(W_inter, axis=1)        # ddof=0
std_s = np.std(fs_inter)                  # ddof=0
std_sd = np.std(std_dev)                  # ddof=0
```
numpy デフォルトは `ddof=0` (母集団標準偏差) → R の `ddof=1` と不一致 → **SD が過小 → 閾値が低すぎ → 特徴選択が緩い**。

**影響:** inter-chromosomal 特徴の選択基準と W 行列の std_dev 基準の両方が R より緩い。

### 4.3 sklearn NMF と R NMF の差異 (注意)

| 項目 | R (NMF::nmf, Brunet) | Python (sklearn NMF, KL) |
|---|---|---|
| MU 更新 | C言語実装 | Python/Cython |
| eps clamping | 10反復ごと | 連続的 |
| 停止基準 | connectivity matrix 安定性 | tolerance (tol) or maxIter |
| nrun 多重リスタート | 組み込みサポート | 手動ループ |
| 初期化 | "random" (NMF パッケージ内蔵) | "random" (sklearn 内蔵) |
| 乱数生成 | R の RNG | numpy の RNG |

**影響:** 同一条件でも解が微妙に異なる可能性がある。Python 再実装は「近似的な再現」であり、完全一致は期待できない。公式比較には R 版 THUNDER を使用する。

---

## 5. 特徴選択閾値の詳細比較

### 5.1 Intra-chromosomal (同一染色体内)

**R:**
```r
filter(feature_score > median(feature_score) + 3 * mad(feature_score) |
       round(feature_score, 10) == 1)
```

**Python:**
```python
intra_sel = (fs_intra > threshold) | (np.round(fs_intra, 10) == 1.0)
# where threshold = med + 3 * mad  (mad は 1.4826 なし)
```

差異まとめ:
- mad: Python は 1.4826 倍の補正なし → 閾値が低い → 多く選択
- round(...) == 1: R では NaN に対して FALSE、Python では zero rows を 0.0 に設定済みなので 1.0 にならない → 実質同等

### 5.2 Inter-chromosomal (異なる染色体間)

**R:**
```r
filter(feature_score > mean(feature_score) + 3 * sd(feature_score) |
       round(feature_score, 10) == 1 |
       std_dev > mean(std_dev) + 3 * sd(std_dev))
```
ここで `std_dev` は W 行列の行ごとの標準偏差。

**Python:**
```python
inter_sel = (
    (fs_inter > mean_s + 3 * std_s) |
    (np.round(fs_inter, 10) == 1.0) |
    (std_dev > mean_sd + 3 * std_sd)
)
```

差異まとめ:
- sd: Python は ddof=0、R は ddof=1 → Python の SD が小さい → 閾値が低い → 多く選択
- W の std_dev 計算: Python `np.std(W_inter, axis=1)` (ddof=0)、R `sd(c_across(...))` (ddof=1) → 同上

---

## 6. Round 3 の比較条件不公正

| 項目 | THUNDER R (Round 3) | THUNDER R (デフォルト) | 影響 |
|---|---|---|---|
| nrun | 1 | 200 | 性能大幅低下 |
| itter (引数名) | 1 | 200 | 同上 (同一パラメータ) |
| maxIter | 2000 | 2000 | 一致 |
| Brunet method | ○ | ○ | 一致 |
| featureScore | ○ | ○ | 一致 |
| 特徴選択閾値 | ○ | ○ | 一致 |

**結論:** Round 3 では THUNDER を nrun=1 で実行し、200回リスタートの best model selection を無効にしていた。これは THUNDER の性能を大幅に過小評価している。Round 4 では公正な nrun での比較が必須。

---

## 7. `run_thunder_generic.R` の確認

現行スクリプト (`src/run_thunder_generic.R`) は:
- デフォルト `nrun = 10` (引数で指定可能)
- `.pbackend = "seq"` (逐次実行)
- Stage 1 → `subset_init_nmf()` → Stage 2 の正規パイプライン
- `get_props` 相当: `sweep(H_final, 2, colSums(H_final), "/")` → 列正規化

Round 3 の呼び出し (`round3_fullgenome_validation.py` line 220):
```python
run_thunder_r(X_mix, feature_names, contact_types, K, nrun=1, ...)
```
→ **nrun=1 で呼んでいたことを確認**。

---

## 8. 修正方針

### Python 再実装 (src/experimental/thunder_reimpl.py) — **修正完了**

1. **mad 定数:** `mad = 1.4826 * np.median(np.abs(fs_intra - med))` ✅ 修正済み
2. **sd ddof:** 全ての `np.std()` を `np.std(..., ddof=1)` ✅ 修正済み
3. **NaN propagation:** R互換の `0*log2(0)=NaN` 挙動 ✅ 修正済み
4. **注意:** Python 再実装はスクリーニング用。公式比較は R 版 THUNDER を使用

### feature_selection.py — **修正完了**

5. **entropy_specificity:** ゼロ行→score=0.0 ✅ 修正済み (R版のNaN→除外と実質同等)
6. **thunder_style_selection:** mad補正1.4826 ✅、ddof=1 ✅ 修正済み
7. **gini_coefficient:** ベクトル化版に改善 ✅

### R 比較スクリプト (src/run_thunder_generic.R)

8. **nrun 探索:** chr19でnrun=1,5,10,30を測定完了:

| nrun | MAE | Pearson r | Time (chr19) | n_selected |
|------|-----|-----------|-------------|------------|
| 1 | 0.03548 | 0.994 | 12s | 3,137 |
| 5 | 0.02712 | 0.998 | 53s | 3,592 |
| 10 | 0.02367 | 0.999 | 106s | 4,688 |
| 30 | 0.02453 | 0.999 | 336s | 5,109 |

nrun=10 で収束 (nrun=30 でMAE微増)。全ゲノムではnrun=10を採用。
9. **計算時間:** nrun=200 × 2段階は非現実的 (chr19で推定7000s)。nrun=10が精度-速度の最適点

### Round 3 レポート修正

10. **manuscript/algorithm_development_round3_ja.md:** "THUNDER R に勝った" という誤った主張を修正 ✅

---

## 9. 監査完了チェックリスト

- [x] thundeR 全関数ソース取得・確認
- [x] NMF::featureScore 実装確認
- [x] NMF Brunet algorithm 更新規則確認
- [x] nrun = リスタート回数であることを実験的に確認
- [x] maxIter = 2000、connectivity stopping 確認
- [x] R mad() の 1.4826 定数確認
- [x] R sd() の ddof=1 確認
- [x] Python 再実装との差異を網羅的に比較
- [x] Round 3 で nrun=1 使用を確認
- [x] GitHub ソース (thundeR v0.0.6) との整合性確認
- [x] 修正方針策定

---

*監査日: 2026-12-31*
*対象: thundeR v0.0.6, NMF v0.28, src/experimental/thunder_reimpl.py*

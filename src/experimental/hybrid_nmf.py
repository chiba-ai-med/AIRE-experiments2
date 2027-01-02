"""Two-stage NMF and hybrid model combining multiple improvements."""
import numpy as np
from scipy.optimize import nnls

from .beta_nmf import BetaMultibandNMF, _group_by_distance, _normalize_bands
from .feature_selection import (
    entropy_specificity, max_loading_ratio, top_two_margin,
    gini_coefficient, select_features, filter_low_count,
)
from .anchor_nmf import (
    successive_projection, robust_spa, distance_aware_anchors,
    estimate_H_from_anchors,
)
from .shared_specific_nmf import estimate_background, subtract_background
from .evaluation import normalize_H_colsum1


class TwoStageNMF:
    """Two-stage NMF: initial fit -> feature selection -> refit.

    Stage 1: Run NMF on all features to get initial W, H.
    Stage 2: Select informative features, re-run NMF on subset.
    Stage 3 (optional): Fix H, recover full W via NNLS.
    """

    def __init__(self, n_components=4, beta=2.0, stage1_beta=None,
                 stage2_beta=None, max_iter=500, stage1_max_iter=None,
                 random_state=42, normalize_h=True, normalize_bands=True,
                 fs_method="entropy", fs_scope="per_band",
                 fs_fraction=0.15, fs_min_total=None,
                 stage2_init="warm", stage2_renormalize=True,
                 bandwidth=1, fs_bandwidth=None):
        self.n_components = n_components
        self.beta = beta
        self.stage1_beta = stage1_beta if stage1_beta is not None else beta
        self.stage2_beta = stage2_beta if stage2_beta is not None else beta
        self.max_iter = max_iter
        self.stage1_max_iter = stage1_max_iter if stage1_max_iter is not None else min(200, max_iter)
        self.random_state = random_state
        self.normalize_h = normalize_h
        self.normalize_bands = normalize_bands
        self.fs_method = fs_method
        self.fs_scope = fs_scope
        self.fs_fraction = fs_fraction
        self.fs_min_total = fs_min_total
        self.stage2_init = stage2_init
        self.stage2_renormalize = stage2_renormalize
        self.bandwidth = bandwidth
        self.fs_bandwidth = fs_bandwidth if fs_bandwidth is not None else bandwidth
        self.W_bands_ = None
        self.H_ = None
        self.selected_features_ = None
        self.band_indices_ = None
        self.stage1_H_ = None
        self.errors_ = []

    def fit(self, X, distances, verbose=False):
        N, M = X.shape
        K = self.n_components

        # Stage 1: initial NMF on all features
        if verbose:
            print("[Stage 1] Initial NMF...", flush=True)
        stage1 = BetaMultibandNMF(
            n_components=K, beta=self.stage1_beta,
            max_iter=self.stage1_max_iter,
            random_state=self.random_state,
            normalize_h=self.normalize_h,
            normalize_bands=self.normalize_bands,
            bandwidth=self.bandwidth,
        )
        stage1.fit(X, distances, verbose=False)
        W1 = stage1.get_W_full()
        H1 = stage1.H_.copy()
        self.stage1_H_ = H1.copy()

        # Feature selection
        if verbose:
            print(f"[Feature Selection] method={self.fs_method}, "
                  f"scope={self.fs_scope}, fraction={self.fs_fraction}",
                  flush=True)

        fs_func = {
            "entropy": entropy_specificity,
            "max_loading": max_loading_ratio,
            "top_two": top_two_margin,
            "gini": gini_coefficient,
        }
        if self.fs_method in fs_func:
            scores = fs_func[self.fs_method](W1, H1)
        else:
            raise ValueError(f"Unknown feature selection method: {self.fs_method}")

        # Optional low-count filtering
        keep_mask = np.ones(N, dtype=bool)
        if self.fs_min_total is not None:
            keep_mask = filter_low_count(X, min_total=self.fs_min_total)

        per_component_scores = None
        if self.fs_scope == "per_band_component":
            per_component_scores = np.abs(W1) * np.mean(H1, axis=1)[np.newaxis, :]

        selected = select_features(
            scores * keep_mask.astype(float),
            distances, top_fraction=self.fs_fraction,
            scope=self.fs_scope,
            per_component_scores=per_component_scores,
            bandwidth=self.fs_bandwidth,
        )
        self.selected_features_ = selected

        n_selected = selected.sum()
        if verbose:
            print(f"  Selected {n_selected}/{N} features "
                  f"({100*n_selected/N:.1f}%)", flush=True)

        if n_selected < K:
            if verbose:
                print("  Too few features selected, using all", flush=True)
            selected = np.ones(N, dtype=bool)

        # Stage 2: re-fit on selected features
        X_sel = X[selected]
        dist_sel = distances[selected]

        if verbose:
            print("[Stage 2] Re-fit on selected features...", flush=True)

        stage2_seed = self.random_state + 1000
        stage2 = BetaMultibandNMF(
            n_components=K, beta=self.stage2_beta,
            max_iter=self.max_iter,
            random_state=stage2_seed,
            normalize_h=self.normalize_h,
            normalize_bands=self.normalize_bands if self.stage2_renormalize else False,
            bandwidth=self.bandwidth,
        )

        if self.stage2_init == "warm":
            W1_sel = W1[selected]
            stage2.fit(X_sel, dist_sel, verbose=False,
                       H_init=H1, W_init=W1_sel)
        else:
            stage2.fit(X_sel, dist_sel, verbose=False)

        self.H_ = stage2.H_.copy()
        self.W_bands_ = stage2.W_bands_
        self.band_indices_ = stage2.band_indices_
        self.n_features_ = N
        self.errors_ = stage2.errors_
        return self

    def get_H_normalized(self):
        cs = self.H_.sum(axis=0, keepdims=True)
        cs[cs == 0] = 1.0
        return self.H_ / cs

    def get_W_full_nnls(self, X, distances):
        """Stage 3: reconstruct full W via NNLS with estimated H."""
        H = self.H_
        band_indices = _group_by_distance(distances)

        if self.normalize_bands:
            X_bands = _normalize_bands(X, band_indices)
        else:
            X_bands = {d: X[idx].copy() for d, idx in band_indices.items()}

        N = X.shape[0]
        K = self.n_components
        W_full = np.zeros((N, K))
        for d, idx in band_indices.items():
            Xd = X_bands[d]
            for i in range(len(idx)):
                w, _ = nnls(H.T, Xd[i])
                W_full[idx[i]] = w
        return W_full


class HybridNMF:
    """Configurable hybrid NMF combining multiple improvements.

    Parameters
    ----------
    fs_method : str or None
        Feature selection method (None = no selection).
    beta : float
        Loss function (2.0=Frobenius, 1.0=KL).
    init_method : str
        "random", "anchor", "anchor_regularized"
    background_method : str or None
        "minimum", "lower_quantile", "robust_lower", None
    weight_method : str
        Band weight method (see weighted_band_nmf.py).
    """

    def __init__(self, n_components=4, max_iter=500, random_state=42,
                 normalize_h=True, normalize_bands=True,
                 fs_method=None, fs_scope="per_band", fs_fraction=0.15,
                 beta=2.0, init_method="random",
                 background_method=None,
                 weight_method="uniform",
                 anchor_lambda=0.0, anchor_neighbors=10,
                 l1_penalty=0.0):
        self.n_components = n_components
        self.max_iter = max_iter
        self.random_state = random_state
        self.normalize_h = normalize_h
        self.normalize_bands = normalize_bands
        self.fs_method = fs_method
        self.fs_scope = fs_scope
        self.fs_fraction = fs_fraction
        self.beta = beta
        self.init_method = init_method
        self.background_method = background_method
        self.weight_method = weight_method
        self.anchor_lambda = anchor_lambda
        self.anchor_neighbors = anchor_neighbors
        self.l1_penalty = l1_penalty
        self.H_ = None
        self.W_full_ = None
        self.selected_features_ = None
        self.band_weights_ = None
        self.background_ = None
        self.anchor_info_ = None
        self.errors_ = []

    def fit(self, X, distances, verbose=False):
        N, M = X.shape
        K = self.n_components

        # 1. Background subtraction
        X_work = X.copy()
        if self.background_method is not None:
            bg = estimate_background(X, distances, self.background_method)
            X_work = subtract_background(X, bg)
            self.background_ = bg

        # 2. Feature selection (two-stage)
        if self.fs_method is not None:
            if verbose:
                print("[Feature selection] Stage 1 NMF...", flush=True)
            pre = BetaMultibandNMF(
                n_components=K, beta=2.0, max_iter=200,
                random_state=self.random_state,
                normalize_h=self.normalize_h,
                normalize_bands=self.normalize_bands,
            )
            pre.fit(X_work, distances, verbose=False)
            W_pre = pre.get_W_full()
            H_pre = pre.H_

            fs_func = {
                "entropy": entropy_specificity,
                "max_loading": max_loading_ratio,
                "top_two": top_two_margin,
                "gini": gini_coefficient,
            }
            scores = fs_func[self.fs_method](W_pre, H_pre)
            per_comp = None
            if self.fs_scope == "per_band_component":
                per_comp = np.abs(W_pre) * np.mean(H_pre, axis=1)[np.newaxis, :]

            selected = select_features(
                scores, distances, self.fs_fraction, self.fs_scope, per_comp,
                bandwidth=self.fs_bandwidth,
            )
            self.selected_features_ = selected
            X_sel = X_work[selected]
            dist_sel = distances[selected]
            if verbose:
                print(f"  Selected {selected.sum()}/{N} features", flush=True)
        else:
            X_sel = X_work
            dist_sel = distances
            self.selected_features_ = np.ones(N, dtype=bool)

        # 3. Compute band weights
        if self.weight_method != "uniform":
            from .weighted_band_nmf import compute_band_weights
            self.band_weights_ = compute_band_weights(
                X_sel, dist_sel, method=self.weight_method, K=K
            )

        # 4. Anchor initialization
        H_init = None
        if self.init_method.startswith("anchor"):
            if verbose:
                print("[Anchor initialization]...", flush=True)
            profiles = distance_aware_anchors(
                X_sel, dist_sel, K, n_neighbors=self.anchor_neighbors
            )
            H_anchor, info = estimate_H_from_anchors(profiles)
            self.anchor_info_ = info
            H_init = H_anchor
            if verbose:
                print(f"  Anchor info: {info}", flush=True)

        # 5. Main NMF fit
        if verbose:
            print(f"[NMF] beta={self.beta}, max_iter={self.max_iter}", flush=True)

        model = BetaMultibandNMF(
            n_components=K, beta=self.beta, max_iter=self.max_iter,
            random_state=self.random_state,
            normalize_h=self.normalize_h,
            normalize_bands=self.normalize_bands,
        )
        model.fit(X_sel, dist_sel, verbose=verbose, H_init=H_init)

        if H_init is not None and self.init_method == "anchor":
            model2 = BetaMultibandNMF(
                n_components=K, beta=self.beta, max_iter=self.max_iter,
                random_state=self.random_state + 500,
                normalize_h=self.normalize_h,
                normalize_bands=self.normalize_bands,
            )
            model2.fit(X_sel, dist_sel, verbose=False)
            if model2.errors_ and model.errors_:
                if model2.errors_[-1][1] < model.errors_[-1][1]:
                    model = model2

        self.H_ = model.H_.copy()
        self.errors_ = model.errors_
        self.n_features_ = N
        self._model = model
        return self

    def get_H_normalized(self):
        cs = self.H_.sum(axis=0, keepdims=True)
        cs[cs == 0] = 1.0
        return self.H_ / cs

    def get_config_dict(self):
        return {
            "n_components": self.n_components,
            "fs_method": self.fs_method,
            "fs_scope": self.fs_scope,
            "fs_fraction": self.fs_fraction,
            "beta": self.beta,
            "init_method": self.init_method,
            "background_method": self.background_method,
            "weight_method": self.weight_method,
            "anchor_lambda": self.anchor_lambda,
            "l1_penalty": self.l1_penalty,
        }

"""
Utilities for running benchmarking pipelines for genomic data transformations

Functions exported
- boxplot_from_cv_dicts
- barplot_from_cv_dicts
- train_linear_classifier
- train_torch_two_layer_classifier
- train_linear_classifier_multi
- train_torch_two_layer_classifier_multi
- train_mme_classifier_multi
- metric_table
"""
import warnings
from typing import List, Dict, Optional, Union, Tuple, Any

import json
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from palettable import wesanderson as wes

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score, accuracy_score

from dataclasses import dataclass
from pathlib import Path
import time

from functools import reduce

import torch
import torch.nn as nn
from torch import optim
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader, random_split

__all__ = [
    "boxplot_from_cv_dicts",
    "barplot_from_cv_dicts",
    "train_linear_classifier",
    "train_torch_two_layer_classifier",
    "train_linear_classifier_multi",
    "train_torch_two_layer_classifier_multi",
    "train_mme_classifier_multi",
    "metric_table"
]

class MultiOmicEncoder(nn.Module):
    """
    One independent encoder per omic view, followed by a shared classifier.

    Architecture
    ------------
    For each omic view:
      Input_i → Linear(dim_i → view_embedding_dim) → ReLU → Dropout

    Then:
      concat(all view embeddings)
        → Linear(joint_dim → hidden_dim) → ReLU → Dropout
        → Linear(hidden_dim → n_classes)
    """

    def __init__(
        self,
        input_dims: dict[str, int],
        view_embedding_dim: int = 16,
        hidden_dim: int = 64,
        n_classes: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()

        self.view_names = list(input_dims.keys())

        # One small encoder per omic view.
        self.encoders = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(dim, view_embedding_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            for name, dim in input_dims.items()
        })

        joint_dim = view_embedding_dim * len(input_dims)

        # Shared classifier over the concatenated embeddings.
        self.classifier = nn.Sequential(
            nn.Linear(joint_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        # Encode each view, then concatenate
        zs = [self.encoders[name](x_dict[name]) for name in self.view_names]
        z = torch.cat(zs, dim=1)
        return self.classifier(z)

def metric_table(results: dict, metric: str, decimals: int = 3,
                        sort_by_mean: bool = False, descending: bool = True,
                        tablefmt: str = "github") -> str:
    """
    Build a pretty 2-column table from a nested results dict:
      - Column 1: 'Key' (top-level key)
      - Column 2: chosen metric formatted as 'mean ± std'

    Parameters
    ----------
    results : dict
        {key: {metric_name: [values], ...}, ...}
    metric : str
        Metric to summarize (e.g., 'test_accuracy').
    decimals : int
        Decimal places for mean and std.
    sort_by_mean : bool
        If True, sort rows by mean of the metric.
    descending : bool
        Sort direction when sort_by_mean is True.
    tablefmt : str
        Table format for tabulate (e.g., 'github', 'pipe', 'simple').

    Returns
    -------
    str
        A formatted table string.
    """
    rows = []
    for key, subdict in results.items():
        vals = subdict.get(metric)
        if not vals:
            m, s = np.nan, np.nan
            formatted = "NA"
        else:
            arr = np.asarray(vals, dtype=float)
            m = float(np.nanmean(arr))
            s = float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else 0.0
            formatted = f"{m:.{decimals}f} ± {s:.{decimals}f}"
        rows.append((key, m, s, formatted))

    if sort_by_mean:
        rows.sort(key=lambda r: (r[1] if not np.isnan(r[1]) else -np.inf),
                  reverse=descending)

    display_rows = [(k, f) for (k, _, __, f) in rows]

    # Try pretty Markdown/ASCII via tabulate; fallback to a basic table
    try:
        from tabulate import tabulate  # pip install tabulate
        return tabulate(display_rows, headers=["Key", metric], tablefmt=tablefmt)
    except Exception:
        width_key = max(len("Key"), *(len(r[0]) for r in display_rows))
        header = f"{'Key'.ljust(width_key)} | {metric}"
        sep = f"{'-'*width_key}-+-{'-'*len(metric)}"
        body = "\n".join(f"{k.ljust(width_key)} | {v}" for k, v in display_rows)
        return f"{header}\n{sep}\n{body}"


def train_mme_classifier_multi(
    data_dict,
    test_size=0.2,
    view_names=None,
    random_state=42,
    cv_splits=5,
    tune_hyperparams=True,
    save_path=None,
):
    """
    Cross-validated training of MultiOmicEncoder across all views jointly.

    Parameters
    ----------
    data_dict : dict
        {
          "Mod 1": {"X": X1, "y": y1},
          "Mod 2": {"X": X2, "y": y2},
          ...
        }
        Assumes same sample order and labels across modalities.
    test_size : float
    random_state : int
    cv_splits : int
    tune_hyperparams : bool
    save_path : str or Path or None

    Returns
    -------
    cv_scores : dict
        {"MultiOmicEncoder": {"fit_time": [...], "score_time": [...],
                              "test_accuracy": [...], "test_f1_macro": [...],
                              "test_roc_auc_ovr": [...]}}
    """

    # ── Device ─────────────────────────────────────────────────────────────
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f'Using device : {device}')

    # ── Inner helpers ──────────────────────────────────────────────────────
    def _build_model(cfg):
        return MultiOmicEncoder(
            input_dims=input_dims,
            view_embedding_dim=cfg["view_emb"],
            hidden_dim=cfg["hidden"],
            n_classes=n_classes,
            dropout=cfg["dropout"],
        ).to(device)

    def _make_tensors(X_views):
        """Standardise each view and return list of float32 tensors + scalers."""
        tensors, scalers = [], {}
        for name, X in X_views.items():
            mean, std = _standardize_fit(X)
            X_s = _standardize_apply(X, mean, std)
            scalers[name] = (mean, std)
            tensors.append(torch.as_tensor(X_s, dtype=torch.float32))
        return tensors, scalers

    def _apply_scalers(X_views, scalers):
        """Apply pre-fit scalers to a dict of arrays, return list of tensors."""
        return [
            torch.as_tensor(
                _standardize_apply(X_views[name], *scalers[name]),
                dtype=torch.float32,
            )
            for name in view_names
        ]

    def _batch_to_dict(x_views_batch):
        """Convert list of per-view tensors to x_dict for model.forward()."""
        return {name: x_views_batch[i].to(device) for i, name in enumerate(view_names)}

    def _train_one(
        X_tr_views,
        y_tr,
        X_va_views,
        y_va,
        cfg,
        patience=50,
        max_epochs=500,
        batch_size=2156,
    ):
        t0 = time.time()

        Xtr_tensors, scalers = _make_tensors(X_tr_views)
        Xva_tensors = _apply_scalers(X_va_views, scalers)

        ytr_t = torch.as_tensor(y_tr, dtype=torch.long)
        yva_t = torch.as_tensor(y_va, dtype=torch.long)

        train_loader = DataLoader(
            TensorDataset(*Xtr_tensors, ytr_t),
            batch_size=batch_size,
            shuffle=True,
        )
        val_loader = DataLoader(
            TensorDataset(*Xva_tensors, yva_t),
            batch_size=2048,
            shuffle=False,
        )

        model = _build_model(cfg)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)

        best_state, best_val, bad = None, float("inf"), 0

        for _ in range(max_epochs):
            # ---- train ----
            model.train()
            for batch in train_loader:
                *x_views, yb = batch
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(_batch_to_dict(x_views)), yb.to(device))
                loss.backward()
                optimizer.step()
                scheduler.step()

            # ---- validate ----
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    *x_views, yb = batch
                    val_loss += (
                        criterion(model(_batch_to_dict(x_views)), yb.to(device)).item()
                        * yb.size(0)
                    )
            val_loss /= len(yva_t)

            if val_loss < best_val - 1e-6:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break

        if best_state:
            model.load_state_dict(best_state)

        model.scalers_ = scalers
        return model, time.time() - t0

    def _evaluate(model, X_views, y_true):
        t0 = time.time()
        tensors = _apply_scalers(X_views, model.scalers_)
        model.eval()
        with torch.no_grad():
            probs = torch.softmax(model(_batch_to_dict(tensors)), dim=1).cpu().numpy()
        score_time = time.time() - t0

        preds = probs.argmax(axis=1)
        acc = accuracy_score(y_true, preds)
        f1 = f1_score(y_true, preds, average="macro", zero_division=0)
        roc = (
            roc_auc_score(y_true, probs[:, 1])
            if n_classes == 2
            else roc_auc_score(y_true, probs, multi_class="ovr", average="macro")
        )
        return acc, f1, roc, score_time


    # ── 1) Prepare data ────────────────────────────────────────────────────────
    
    result = {}
    
    for exp_name, entry in data_dict.items():
        print(f"\n{'='*50}")
        print(f"Running experiment: {exp_name}")
        print(f"{'='*50}")
    
        X_list = entry["X"]
        y_raw  = entry["y"]
    
        le    = LabelEncoder()
        y_enc = le.fit_transform(np.asarray(y_raw))
        n_classes = len(le.classes_)
    
        view_names_auto = [f"View_{i}" for i in range(len(X_list))]
        X_by_view  = {name: np.asarray(X) for name, X in zip(view_names_auto, X_list)}
        input_dims = {name: X.shape[1] for name, X in X_by_view.items()}
        view_names = list(input_dims.keys())

        # ── 2) CV splits ───────────────────────────────────────────────────────
        skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
        cv_splits_list = list(skf.split(np.zeros(len(y_enc)), y_enc))
    
        # ── 3) Hyperparameter grid ─────────────────────────────────────────────
        grid: List[Dict[str, Any]] = [
            {"view_emb": 16, "hidden": 64,  "lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.25},
            {"view_emb": 16, "hidden": 128, "lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.25},
            {"view_emb": 32, "hidden": 64,  "lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.25},
            {"view_emb": 32, "hidden": 128, "lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.25},
            {"view_emb": 16, "hidden": 64,  "lr": 1e-4, "weight_decay": 1e-4, "dropout": 0.25},
            {"view_emb": 32, "hidden": 128, "lr": 1e-4, "weight_decay": 1e-4, "dropout": 0.25},
        ]

        # ── 4) CV loop ─────────────────────────────────────────────────────────
        scores = {
            k: []
            for k in [
                "fit_time",
                "score_time",
                "test_accuracy",
                "test_f1_macro",
                "test_roc_auc_ovr",
            ]
        }
    
        for fold, (tr_idx, va_idx) in enumerate(cv_splits_list):
            print(f"Fold {fold + 1}/{cv_splits} ...", end=" ")
    
            X_tr_views = {name: X[tr_idx] for name, X in X_by_view.items()}
            X_va_views = {name: X[va_idx] for name, X in X_by_view.items()}
            y_tr, y_va = y_enc[tr_idx], y_enc[va_idx]
    
            # Optional hyperparameter tuning via inner CV
            if tune_hyperparams:
                inner_skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
                in_tr, in_va = next(inner_skf.split(np.zeros(len(y_tr)), y_tr))
    
                best_cfg, best_inner_acc = grid[0], -1.0
                for cfg in grid:
                    m, _ = _train_one(
                        {n: X[in_tr] for n, X in X_tr_views.items()},
                        y_tr[in_tr],
                        {n: X[in_va] for n, X in X_tr_views.items()},
                        y_tr[in_va],
                        cfg,
                        max_epochs=100,
                    )
                    acc, _, _, _ = _evaluate(
                        m,
                        {n: X[in_va] for n, X in X_tr_views.items()},
                        y_tr[in_va],
                    )
                    if acc > best_inner_acc:
                        best_inner_acc, best_cfg = acc, cfg
            else:
                best_cfg = grid[0]
    
            # Full fold training and evaluation
            model, fit_time = _train_one(X_tr_views, y_tr, X_va_views, y_va, best_cfg)
            acc, f1, roc, score_time = _evaluate(model, X_va_views, y_va)
    
            scores["fit_time"].append(fit_time)
            scores["score_time"].append(score_time)
            scores["test_accuracy"].append(acc)
            scores["test_f1_macro"].append(f1)
            scores["test_roc_auc_ovr"].append(roc)
    
            print(f"acc={acc:.3f}  f1={f1:.3f}  roc_auc={roc:.3f}")
    
        # ── 5) Save (optional) ─────────────────────────────────────────────────
        result[exp_name] = scores
    
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(
                {
                    k: {m: [float(v) for v in vals] for m, vals in v.items()}
                    for k, v in result.items()
                },
                f,
                indent=2,
            )

    return result

def train_torch_two_layer_classifier_multi(
    data_dict,
    test_size: float = 0.2,
    random_state: int = 42,
    cv_splits: int = 5,
    tune_hyperparams: bool = True,
    save_path=None,
):
    """
    Parameters
    ----------
    data_dict : dict
        {
          "Mod 1": {"X": X1, "y": y1},
          "Mod 2": {"X": X2, "y": y2},
          ...
        }
        Assumes identical sample order across modalities (same patients).
    test_size : float
    random_state : int
    cv_splits : int
    tune_hyperparams : bool
    save_path : str | Path | None
        If provided, saves the CV scores dict as JSON.

    Returns
    -------
    cv_scores_by_mod : dict
        {"Mod name": {"fit_time": [...], "score_time": [...],
                      "test_accuracy": [...], "test_f1_macro": [...],
                      "test_roc_auc_ovr": [...]}, ...}
    """
    import json
    from pathlib import Path
    import time
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold
    from sklearn.preprocessing import LabelEncoder

    # 1) Define shared splits from the first modality's labels
    first_key = next(iter(data_dict))
    y_ref = np.asarray(data_dict[first_key]["y"])

    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    cv_splits_list = list(skf.split(np.zeros_like(y_ref), y_ref))

    device = _get_device()

    # Hyperparameter grid (same spirit as your single-modality function)
    grid = [
        {"hidden": 64,  "lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.0},
        {"hidden": 128, "lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.1},
        {"hidden": 64,  "lr": 3e-4, "weight_decay": 1e-4, "dropout": 0.0},
    ]

    def eval_on_val(model, X_val, y_val, n_classes: int):
        # Standardize with model's stored mean_/std_, run forward pass, compute metrics
        mean, std = model.mean_, model.std_
        X_val_s = _standardize_apply(X_val, mean, std)
        X_val_t, _ = _to_tensor(X_val_s, None, device)
        loader = DataLoader(TensorDataset(X_val_t), batch_size=2156, shuffle=False)

        probs = []
        model.eval()
        with torch.no_grad():
            for (xb,) in loader:
                logits = model(xb)
                probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        proba = np.vstack(probs)
        metrics = _evaluate_probs(y_val, proba, classes_=np.arange(n_classes))
        return metrics

    def to_serializable_cv(cv_dict):
        out = {}
        for k, v in cv_dict.items():
            if hasattr(v, "tolist"):
                out[k] = v.tolist()
            else:
                out[k] = v
        return out

    cv_scores_by_mod = {}

    # 2) Train/evaluate per modality using shared splits/folds
    for mod_name, payload in data_dict.items():
        X = np.asarray(payload["X"], dtype=np.float32)
        y = np.asarray(payload["y"])

        # Encode labels to 0..K-1 for torch
        le = LabelEncoder()
        y = le.fit_transform(y)
        n_classes = len(le.classes_)

        # Hyperparameter selection using the shared folds on the training set
        best_cfg = grid[0]
        if tune_hyperparams:
            best_score = -np.inf
            for cfg in grid:
                fold_scores = []
                for tr_idx, val_idx in cv_splits_list:
                    X_tr, X_val = X[tr_idx], X[val_idx]
                    y_tr, y_val = y[tr_idx], y[val_idx]
                    model, _fit_time = _train_one(
                        X_tr, y_tr, X_val, y_val, n_classes=n_classes,
                        hidden=cfg["hidden"], lr=cfg["lr"],
                        weight_decay=cfg["weight_decay"], dropout=cfg["dropout"],
                        early_stopping=True, patience=50, device=device
                    )
                    metrics = eval_on_val(model, X_val, y_val, n_classes=n_classes)
                    fold_scores.append(metrics["f1_macro"])
                avg = float(np.mean(fold_scores))
                if avg > best_score:
                    best_score = avg
                    best_cfg = cfg

        # Cross-validated scores on the training set using the shared folds
        fit_times, score_times = [], []
        test_accuracy, test_f1_macro, test_roc_auc_ovr = [], [], []

        for tr_idx, val_idx in cv_splits_list:
            X_tr, X_val = X[tr_idx], X[val_idx]
            y_tr, y_val = y[tr_idx], y[val_idx]

            model, fit_time = _train_one(
                X_tr, y_tr, X_val, y_val, n_classes=n_classes,
                hidden=best_cfg["hidden"], lr=best_cfg["lr"],
                weight_decay=best_cfg["weight_decay"], dropout=best_cfg["dropout"],
                early_stopping=True, patience=50, device=device
            )

            start_s = time.time()
            metrics = eval_on_val(model, X_val, y_val, n_classes=n_classes)
            score_time = time.time() - start_s

            test_accuracy.append(metrics["accuracy"])
            test_f1_macro.append(metrics["f1_macro"])
            test_roc_auc_ovr.append(metrics["roc_auc_ovr"])
            fit_times.append(fit_time)
            score_times.append(score_time)

        cv_res = {
            "fit_time": np.array(fit_times),
            "score_time": np.array(score_times),
            "test_accuracy": np.array(test_accuracy),
            "test_f1_macro": np.array(test_f1_macro),
            "test_roc_auc_ovr": np.array(test_roc_auc_ovr),
        }
        cv_scores_by_mod[mod_name] = to_serializable_cv(cv_res)

    # 3) Optional: save as JSON
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with save_path.open("w") as f:
            json.dump(cv_scores_by_mod, f, indent=2)

    return cv_scores_by_mod


def train_linear_classifier_multi(
    data_dict,
    test_size=0.2,
    random_state=42,
    cv_splits=5,
    tune_hyperparams=True,
    save_path=None
):
    """
    Parameters
    ----------
    data_dict : dict
        {
          "Mod 1": {"X": X1, "y": y1},
          "Mod 2": {"X": X2, "y": y2},
          ...
        }
        Assumes same sample order across modalities (same patients in the same order).
    test_size : float
    random_state : int
    cv_splits : int
    tune_hyperparams : bool
    save_path : str or Path or None
        If provided, saves the CV scores dict as JSON.

    Returns
    -------
    cv_scores_by_mod : dict
        {"Mod name": cv_scores_dict, ...} where cv_scores_dict is the output of
        sklearn.model_selection.cross_validate (arrays converted to lists).
    """
    import json
    from pathlib import Path
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import (
        StratifiedShuffleSplit, StratifiedKFold, GridSearchCV, cross_validate
    )
    from sklearn.pipeline import Pipeline

    # Pick a reference modality to define the splits
    first_key = next(iter(data_dict))
    X_ref = data_dict[first_key]["X"]
    y_ref = np.asarray(data_dict[first_key]["y"])

    # 2) Fixed CV folds on the training set (shared across modalities)
    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    cv_splits_list = list(skf.split(np.zeros_like(y_ref), y_ref))

    # Base pipeline (same as your original)
    base_pipe = Pipeline(steps=[
        ("clf", LogisticRegression(solver="liblinear", max_iter=1000))
        # Consider solver="lbfgs" or "saga" for larger/multiclass datasets
    ])

    # Hyperparameter grid (if tuning)
    param_grid = {
        "clf__C": [0.01, 0.1, 1.0, 10.0]
    }

    # Common scoring (as in your original)
    scoring = {
        "accuracy": "accuracy",
        "f1_macro": "f1_macro",
        "roc_auc_ovr": "roc_auc_ovr",
    }

    def to_serializable_cv(cv_dict):
        out = {}
        for k, v in cv_dict.items():
            if hasattr(v, "tolist"):
                out[k] = v.tolist()
            else:
                out[k] = v
        return out

    cv_scores_by_mod = {}

    for mod_name, payload in data_dict.items():
        X = np.asarray(payload["X"])
        y = np.asarray(payload["y"])

        # Optional sanity checks
        if len(y) != len(y_ref):
            raise ValueError(f"Modality {mod_name}: y length differs from reference.")
        # If you need strict identity of labels order, uncomment:
        if not np.array_equal(y, y_ref):
            raise ValueError(f"Modality {mod_name}: y differs from reference ordering/values.")

        # Choose model (with/without hyperparameter tuning) using shared CV folds
        if tune_hyperparams:
            grid = GridSearchCV(
                base_pipe,
                param_grid=param_grid,
                cv=cv_splits_list,     # same folds for all modalities
                scoring="f1_macro",
                n_jobs=-1
            )
            grid.fit(X, y)
            model = grid.best_estimator_
        else:
            model = base_pipe  # unfitted; cross_validate will fit per fold

        # Cross-validated scores on the training set using the shared folds
        cv_res = cross_validate(
            model,
            X, y,
            cv=cv_splits_list,        # same folds for all modalities
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False
        )

        cv_scores_by_mod[mod_name] = to_serializable_cv(cv_res)

    # Optional: save to disk
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with save_path.open("w") as f:
            json.dump(cv_scores_by_mod, f, indent=2)

    return cv_scores_by_mod


# ---------- Small utilities ----------

def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    # Apple Silicon (MPS)
    if torch.backends.mps.is_available():  # type: ignore[attr-defined]
        return torch.device("mps")
    return torch.device("cpu")

def _to_tensor(X: np.ndarray, y: Optional[np.ndarray] = None, device: Optional[torch.device] = None):
    device = device or _get_device()
    X_t = torch.as_tensor(X, dtype=torch.float32, device=device)
    y_t = None if y is None else torch.as_tensor(y, dtype=torch.long, device=device)
    return X_t, y_t

def _standardize_fit(X: np.ndarray):
    mean = np.asarray(X, dtype = np.float64).mean(axis=0, keepdims=True)
    std = np.asarray(X, dtype = np.float64).std(axis=0, keepdims=True)
    std = np.where(std == 0, 1.0, std)
    return mean, std

def _standardize_apply(X: np.ndarray, mean: np.ndarray, std: np.ndarray):
    return (np.asarray(X, dtype = np.float64) - mean) / std

# ---------- Model and wrapper ----------

class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)

@dataclass
class TorchClassifier:
    model: nn.Module
    mean_: np.ndarray
    std_: np.ndarray
    classes_: np.ndarray
    device: torch.device

    def predict_proba(self, X: np.ndarray, batch_size: int = 2156) -> np.ndarray:
        self.model.eval()
        Xs = _standardize_apply(X, self.mean_, self.std_)
        X_t, _ = _to_tensor(Xs, None, self.device)
        loader = DataLoader(TensorDataset(X_t), batch_size=batch_size)
        probs = []
        with torch.no_grad():
            for (xb,) in loader:
                logits = self.model(xb)
                prob = torch.softmax(logits, dim=1).cpu().numpy()
                probs.append(prob)
        return np.vstack(probs)

    def predict(self, X: np.ndarray, batch_size: int = 2156) -> np.ndarray:
        proba = self.predict_proba(X, batch_size=batch_size)
        idx = np.argmax(proba, axis=1)
        return self.classes_[idx]

# ---------- Training helpers ----------

def _train_one(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: Optional[np.ndarray],
    y_val: Optional[np.ndarray],
    n_classes: int,
    hidden: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.0,
    batch_size: int = 2156,
    max_epochs: int = 500,
    early_stopping: bool = True,
    patience: int = 50,
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, float]:
    device = device or _get_device()

    # Standardize using TRAIN ONLY
    mean, std = _standardize_fit(X_tr)
    X_trs = _standardize_apply(X_tr, mean, std)
    X_vs = None if X_val is None else _standardize_apply(X_val, mean, std)

    Xtr_t, ytr_t = _to_tensor(X_trs, y_tr, device)
    train_ds = TensorDataset(Xtr_t, ytr_t)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    if X_val is not None and y_val is not None:
        Xval_t, yval_t = _to_tensor(X_val, y_val, device)
        val_ds = TensorDataset(Xval_t, yval_t)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    else:
        val_loader = None

    model = MLP(in_dim=X_tr.shape[1], hidden=hidden, out_dim=n_classes, dropout=dropout).to(device)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = np.inf
    best_state = None
    no_improve = 0
    start = time.time()

    for epoch in range(max_epochs):
        model.train()
        for xb, yb in train_loader:
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            n = 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    logits = model(xb)
                    loss = loss_fn(logits, yb)
                    val_loss += loss.item() * xb.size(0)
                    n += xb.size(0)
            val_loss /= max(n, 1)
            # Early stopping on val loss
            if val_loss + 1e-7 < best_val:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
            if early_stopping and no_improve >= patience:
                break

    fit_time = time.time() - start

    if best_state is not None:
        model.load_state_dict(best_state)

    # Return model and also the train mean/std to be stored by caller
    model.mean_ = mean
    model.std_ = std
    return model, fit_time

def _evaluate_probs(y_true: np.ndarray, proba: np.ndarray, classes_: np.ndarray) -> Dict[str, float]:
    y_pred = classes_[np.argmax(proba, axis=1)]
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    # AUC
    try:
        if proba.shape[1] > 2:
            auc = roc_auc_score(y_true, proba, multi_class="ovr")
        else:
            auc = roc_auc_score(y_true, proba[:, 1])
    except Exception:
        auc = np.nan
    return {"accuracy": acc, "f1_macro": f1, "roc_auc_ovr": auc}

# ---------- Main function (PyTorch) ----------

def train_torch_two_layer_classifier(
    X, y,
    test_size: float = 0.2,
    random_state: int = 42,
    cv_splits: int = 5,
    tune_hyperparams: bool = True,
) -> Tuple[TorchClassifier, Dict[str, np.ndarray], str, np.ndarray, float]:

    # Numpy arrays
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)

    # Encode labels to integers 0..K-1
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    classes = le.classes_
    n_classes = len(classes)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=test_size, random_state=random_state, stratify=y_enc
    )

    device = _get_device()

    # Hyperparameters (simple grid)
    grid: List[Dict[str, Any]] = [
        {"hidden": 64, "lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.0},
        {"hidden": 128, "lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.1},
        {"hidden": 64, "lr": 3e-4, "weight_decay": 1e-4, "dropout": 0.0},
    ]
    best_cfg = grid[0]

    if tune_hyperparams:
        # 3-fold CV on training set to pick best by mean f1_macro
        inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
        best_score = -np.inf
        for cfg in grid:
            fold_scores = []
            for tr_idx, val_idx in inner_cv.split(X_train, y_train):
                X_tr, X_val = X_train[tr_idx], X_train[val_idx]
                y_tr, y_val = y_train[tr_idx], y_train[val_idx]
                model, _ = _train_one(
                    X_tr, y_tr, X_val, y_val, n_classes=n_classes,
                    hidden=cfg["hidden"], lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                    dropout=cfg["dropout"], early_stopping=True, patience=8, device=device
                )
                # Predict on val
                mean, std = model.mean_, model.std_
                X_val_s = _standardize_apply(X_val, mean, std)
                X_val_t, _ = _to_tensor(X_val_s, None, device)
                loader = DataLoader(TensorDataset(X_val_t), batch_size=2156, shuffle=False)
                probs = []
                model.eval()
                with torch.no_grad():
                    for (xb,) in loader:
                        logits = model(xb)
                        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
                proba = np.vstack(probs)
                metrics = _evaluate_probs(y_val, proba, classes_=np.arange(n_classes))
                fold_scores.append(metrics["f1_macro"])
            avg = float(np.mean(fold_scores))
            if avg > best_score:
                best_score = avg
                best_cfg = cfg

    # Cross-validated scores on the training set (outer CV with chosen/best cfg)
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    test_accuracy, test_f1_macro, test_roc_auc_ovr = [], [], []
    fit_times, score_times = [], []

    for tr_idx, val_idx in cv.split(X_train, y_train):
        X_tr, X_val = X_train[tr_idx], X_train[val_idx]
        y_tr, y_val = y_train[tr_idx], y_train[val_idx]
        model, fit_time = _train_one(
            X_tr, y_tr, X_val, y_val, n_classes=n_classes,
            hidden=best_cfg["hidden"], lr=best_cfg["lr"],
            weight_decay=best_cfg["weight_decay"], dropout=best_cfg["dropout"],
            early_stopping=True, patience=8, device=device
        )
        # Evaluate
        start_s = time.time()
        mean, std = model.mean_, model.std_
        X_val_s = _standardize_apply(X_val, mean, std)
        X_val_t, _ = _to_tensor(X_val_s, None, device)
        loader = DataLoader(TensorDataset(X_val_t), batch_size=2156, shuffle=False)
        probs = []
        model.eval()
        with torch.no_grad():
            for (xb,) in loader:
                logits = model(xb)
                probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        proba = np.vstack(probs)
        score_time = time.time() - start_s

        metrics = _evaluate_probs(y_val, proba, classes_=np.arange(n_classes))
        test_accuracy.append(metrics["accuracy"])
        test_f1_macro.append(metrics["f1_macro"])
        test_roc_auc_ovr.append(metrics["roc_auc_ovr"])
        fit_times.append(fit_time)
        score_times.append(score_time)

    cv_scores = {
        "fit_time": np.array(fit_times),
        "score_time": np.array(score_times),
        "test_accuracy": np.array(test_accuracy),
        "test_f1_macro": np.array(test_f1_macro),
        "test_roc_auc_ovr": np.array(test_roc_auc_ovr),
    }

    # Train final model on full training set with best cfg (use a small validation split for early stopping)
    # Create 90/10 split from training for early stopping
    val_fraction = 0.1
    n_train = X_train.shape[0]
    n_val = max(1, int(n_train * val_fraction))
    idx = np.arange(n_train)
    rng = np.random.RandomState(random_state)
    rng.shuffle(idx)
    val_idx = idx[:n_val]
    tr_idx = idx[n_val:]
    model, _ = _train_one(
        X_train[tr_idx], y_train[tr_idx], X_train[val_idx], y_train[val_idx],
        n_classes=n_classes,
        hidden=best_cfg["hidden"], lr=best_cfg["lr"], weight_decay=best_cfg["weight_decay"],
        dropout=best_cfg["dropout"], early_stopping=True, patience=8, device=device
    )

    # Wrap as predictor (stores scaler and label mapping)
    best_model = TorchClassifier(
        model=model,
        mean_=model.mean_,
        std_=model.std_,
        classes_=classes,           # external labels
        device=device
    )

    # Test-set evaluation
    y_pred = best_model.predict(X_test)
    try:
        proba = best_model.predict_proba(X_test)
        if proba.shape[1] > 2:
            test_auc = roc_auc_score(y_test, proba, multi_class="ovr")
        else:
            test_auc = roc_auc_score(y_test, proba[:, 1])
    except Exception:
        test_auc = np.nan

    report = classification_report(y_test, y_pred, target_names=[str(c) for c in classes])
    cm = confusion_matrix(y_test, y_pred)

    return best_model, cv_scores, report, cm, test_auc


def train_linear_classifier(
    X, y,
    test_size=0.2,
    random_state=42,
    cv_splits=5,
    tune_hyperparams=True
):
    """
    Train a linear classifier (LogisticRegression) with:
      - train/test split,
      - cross-validation on the training set (with optional hyperparameter tuning),
      - final evaluation on the test set.

    Returns
    -------
    best_model : fitted sklearn Pipeline
    cv_results : dict of cross-validated scores on the training set
    test_report : str classification report on the held-out test set
    test_confusion_matrix : ndarray
    test_auc : float (ROC AUC, binary or OVR multi-class)
    """
    # Split (stratify preserves class proportions)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Linear pipeline: standardise features -> logistic regression
    base_pipe = Pipeline(steps=[
        ("clf", LogisticRegression(solver="liblinear", max_iter=1000))
        # For large datasets or multiclass, consider solver="lbfgs" or "saga"
    ])

    # Cross-validation setup
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    if tune_hyperparams:
        # Simple grid over C (regularisation strength)
        param_grid = {
            "clf__C": [0.01, 0.1, 1.0, 10.0]
        }
        grid = GridSearchCV(
            base_pipe,
            param_grid=param_grid,
            cv=cv,
            scoring="f1_macro",   # robust to class imbalance/multiclass
            n_jobs=-1
        )
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_
    else:
        best_model = base_pipe.fit(X_train, y_train)

    # Cross-validated scores on the training set (with the chosen/best pipeline)
    scoring = {
        "accuracy": "accuracy",
        "f1_macro": "f1_macro",
        "roc_auc_ovr": "roc_auc_ovr"  # works for binary and multiclass
    }
    cv_scores = cross_validate(best_model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)

    # Fit on full training set (GridSearchCV already fit; otherwise refit)
    if not tune_hyperparams:
        best_model.fit(X_train, y_train)

    # Evaluate on the test set
    y_pred = best_model.predict(X_test)

    # AUC: use probability estimates; fall back gracefully if not available
    try:
        proba = best_model.predict_proba(X_test)
        if proba.ndim == 2 and proba.shape[1] > 2:
            test_auc = roc_auc_score(y_test, proba, multi_class="ovr")
        else:
            test_auc = roc_auc_score(y_test, proba[:, 1])
    except Exception:
        test_auc = np.nan

    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    return best_model, cv_scores, report, cm, test_auc

def barplot_from_cv_dicts(
    results: Union[List[Dict[str, np.ndarray]], Dict[str, Dict[str, np.ndarray]]],
    key: str,
    labels: Optional[List[str]] = None,
    title: Optional[str] = None,
    ylabel: Optional[str] = None,
    show_points: bool = True,
    figsize: Tuple[float, float] = (7, 5),
    palette: Optional[Union[str, list]] = wes.Darjeeling2_5.hex_colors,
    y_min: float = 0.5,              # y-axis start
    errorbar: Union[str, tuple] = "sd",  # 'sd' | 'se' | ('ci', 95)
    capsize: float = 0.12,           # width of error bar caps
):
    """
    Create a Seaborn bar plot for a chosen key across multiple cross-validated result dicts.

    Parameters
    ----------
    results : list of dicts OR dict of name->dict
        Each dict should contain arrays for keys like 'test_accuracy', 'test_f1_macro', etc.
    key : str
        The metric to plot (e.g., 'test_accuracy', 'test_f1_macro', 'test_roc_auc_ovr', 'fit_time').
    labels : list of str, optional
        Labels for each dict (used on the x-axis). If `results` is a dict, keys are used as labels.
    title : str, optional
        Plot title.
    ylabel : str, optional
        Y-axis label (defaults to `key`).
    show_points : bool, default True
        Overlay individual CV fold scores as jittered points.
    figsize : tuple, default (7, 5)
        Figure size in inches.
    palette : str or list, optional
        Seaborn palette name or list of colors.
    y_min : float, default 0.5
        Minimum value for the y-axis (0.5 = chance level for binary accuracy).
    errorbar : str or tuple, default 'sd'
        Error bar type passed to seaborn:
            'sd'       → ±1 standard deviation
            ('ci', 95) → 95% bootstrap confidence interval
            'se'       → standard error
    capsize : float, default 0.12
        Width of the error bar caps.

    Returns
    -------
    ax : matplotlib.axes.Axes
        The bar plot axes.
    df_long : pd.DataFrame
        Long-form DataFrame used for plotting with columns ['label', 'value'].
    """

    # Normalize input to labels + list of dicts
    if isinstance(results, dict) and all(isinstance(v, dict) for v in results.values()):
        labels_in = list(results.keys())
        dicts = list(results.values())
    elif isinstance(results, list):
        dicts = results
        if labels is not None:
            labels_in = labels
            if len(labels_in) != len(dicts):
                raise ValueError("labels length must match number of result dicts.")
        else:
            labels_in = [f"Run {i+1}" for i in range(len(dicts))]
    else:
        raise TypeError("results must be a list of dicts or a dict[label->dict].")

    # Build long-form DataFrame
    rows = []
    for lbl, d in zip(labels_in, dicts):
        if key not in d:
            warnings.warn(f"Key '{key}' not found in results for '{lbl}'; skipping.", RuntimeWarning)
            continue
        vals = np.asarray(d[key]).ravel()
        vals = vals[~np.isnan(vals)]
        rows.extend([{"label": lbl, "value": float(v)} for v in vals])

    df_long = pd.DataFrame(rows)
    if df_long.empty:
        raise ValueError(f"No data to plot for key '{key}'. Check your inputs.")

    # Plot
    fig, ax = plt.subplots(figsize=figsize)

    sns.barplot(
        data=df_long,
        x="label",
        y="value",
        hue="label",
        palette=palette,
        errorbar=errorbar,
        capsize=capsize,
        legend=False,
        ax=ax,
    )

    if show_points:
        sns.stripplot(
            data=df_long,
            x="label",
            y="value",
            color="k",
            alpha=0.5,
            size=3,
            jitter=0.15,
            ax=ax,
        )

    # Y-axis start
    current_top = ax.get_ylim()[1]
    ax.set_ylim(y_min, current_top)

    # Formatting
    ax.set_xlabel("")
    ax.set_ylabel(ylabel if ylabel is not None else key)
    ax.axhline(y_min, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
    if title:
        ax.set_title(title)

    plt.xticks(rotation=20)
    sns.despine()
    plt.tight_layout()

    return ax, df_long


def boxplot_from_cv_dicts(
    results: Union[List[Dict[str, np.ndarray]], Dict[str, Dict[str, np.ndarray]]],
    key: str,
    labels: Optional[List[str]] = None,
    title: Optional[str] = None,
    ylabel: Optional[str] = None,
    show_points: bool = True,
    figsize: Tuple[float, float] = (7, 5),
    palette: Optional[str] = wes.Darjeeling2_5.hex_colors,
):
    """
    Create a Seaborn box plot for a chosen key across multiple cross-validated result dicts.

    Parameters
    ----------
    results : list of dicts OR dict of name->dict
        Each dict should contain arrays for keys like 'test_accuracy', 'test_f1_macro', etc.
    key : str
        The metric to plot (e.g., 'test_accuracy', 'test_f1_macro', 'test_roc_auc_ovr', 'fit_time').
    labels : list of str, optional
        Labels for each dict (used on the x-axis). If `results` is a dict, keys are used as labels.
    title : str, optional
        Plot title.
    ylabel : str, optional
        Y-axis label (defaults to `key`).
    show_points : bool, default True
        Overlay individual CV fold scores as jittered points.
    figsize : tuple, default (7, 5)
        Figure size in inches.
    palette : str or list, optional
        Seaborn palette name or list of colors.

    Returns
    -------
    ax : matplotlib.axes.Axes
        The box plot axes.
    df_long : pd.DataFrame
        Long-form DataFrame used for plotting with columns ['label', 'value'].
    """
    # Normalize input to labels + list of dicts
    if isinstance(results, dict) and all(isinstance(v, dict) for v in results.values()):
        labels_in = list(results.keys())
        dicts = list(results.values())
    elif isinstance(results, list):
        dicts = results
        if labels is not None:
            labels_in = labels
            if len(labels_in) != len(dicts):
                raise ValueError("labels length must match number of result dicts.")
        else:
            labels_in = [f"Run {i+1}" for i in range(len(dicts))]
    else:
        raise TypeError("results must be a list of dicts or a dict[label->dict].")

    # Build long-form DataFrame
    rows = []
    for lbl, d in zip(labels_in, dicts):
        if key not in d:
            warnings.warn(f"Key '{key}' not found in results for '{lbl}'; skipping.", RuntimeWarning)
            continue
        vals = np.asarray(d[key]).ravel()
        # drop NaNs to avoid plotting issues
        vals = vals[~np.isnan(vals)]
        for v in vals:
            rows.append({"label": lbl, "value": float(v)})

    df_long = pd.DataFrame(rows)
    if df_long.empty:
        raise ValueError(f"No data to plot for key '{key}'. Check your inputs.")

    # Plot
    plt.figure(figsize=figsize)
    ax = sns.boxplot(data=df_long, x="label", y="value", hue="label", palette=palette)
    if show_points:
        sns.stripplot(data=df_long, x="label", y="value", color="k", alpha=0.5, size=3, jitter=0.15)

    ax.set_xlabel("")
    ax.set_ylabel(ylabel if ylabel is not None else key)
    if title:
        ax.set_title(title)
    plt.xticks(rotation=20)
    sns.despine()
    plt.tight_layout()
    return ax, df_long

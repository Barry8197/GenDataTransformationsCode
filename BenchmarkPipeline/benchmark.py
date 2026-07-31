"""
Utilities for running benchmarking pipelines for genomic data transformations

Functions exported

boxplot_from_cv_dicts
barplot_from_cv_dicts
train_linear_classifier_multi
train_torch_two_layer_classifier_multi
train_mme_classifier_multi
metric_table
cv_dict_to_excel
plot_grouped_barplot
plot_grouped_boxplot
"""

import warnings
from typing import List, Dict, Optional, Union, Tuple, Any

import json
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from palettable import wesanderson as wes

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

from dataclasses import dataclass
from pathlib import Path
import time

import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import TensorDataset, DataLoader


__all__ = [
    "boxplot_from_cv_dicts",
    "barplot_from_cv_dicts",
    "train_linear_classifier_multi",
    "train_torch_two_layer_classifier_multi",
    "train_mme_classifier_multi",
    "metric_table",
    "cv_dict_to_excel",
    "plot_grouped_barplot",
    "plot_grouped_boxplot"
]

#── Fixed configs ───────────────────────────────────────────────────────────────

_MLP_CFG = {"hidden": 128, "lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.1}

_MME_CFG = {
    "view_emb": 32,
    "hidden": 128,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "dropout": 0.25,
}

#── Models ──────────────────────────────────────────────────────────────────────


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
        view_embedding_dim: int = 32,
        hidden_dim: int = 128,
        n_classes: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()

        self.view_names = list(input_dims.keys())

        self.encoders = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(dim, view_embedding_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                )
                for name, dim in input_dims.items()
            }
        )

        joint_dim = view_embedding_dim * len(input_dims)

        self.classifier = nn.Sequential(
            nn.Linear(joint_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        zs = [self.encoders[name](x_dict[name]) for name in self.view_names]
        z = torch.cat(zs, dim=1)
        return self.classifier(z)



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


#── Small utilities ─────────────────────────────────────────────────────────────

def _split_key(key):
    """'integration_nn' -> ('integration', 'nn'); 'single_linear' -> ('single', 'linear')."""
    section, _, model = key.partition("_")
    if not _:
        raise ValueError(
            f"Key '{key}' doesn't look like '{{section}}_{{model}}' "
            "(e.g. 'single_linear', 'integration_nn')."
        )
    return section, model
 
 
def _long_format(results, section, metric):
    """Reshape the flat {section}_{model} dict into a tidy long-form
    DataFrame with columns [model, category, value], restricted to the
    requested section. NaNs are dropped automatically.
    """
    rows = []
    for key, cat_dict in results.items():
        key_section, model = _split_key(key)
        if key_section != section:
            continue
        for category, metrics in cat_dict.items():
            if metric not in metrics:
                continue
            for v in metrics[metric]:
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    continue
                rows.append({"model": model, "category": category, "value": v})
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(
            f"No data found for section='{section}', metric='{metric}'. "
            "Check the metric name, and that at least one key in `results` "
            f"starts with '{section}_'."
        )
    return df
 
 
def _default_category_order(results, section):
    for key, cat_dict in results.items():
        key_section, _ = _split_key(key)
        if key_section == section:
            return list(cat_dict.keys())
    raise ValueError(f"No key in `results` starts with '{section}_'.")
 
 
def _default_model_order(results, section):
    models = []
    for key in results:
        key_section, model = _split_key(key)
        if key_section == section and model not in models:
            models.append(model)
    return models
 
 
def _finish_axes(ax, category_order, n_models, ylabel, metric, title):
    ax.set_xlabel("")
    ax.set_ylabel(ylabel or metric.replace("test_", "").replace("_", " ").title())
    if title:
        ax.set_title(title)
    ax.set_xticks(range(len(category_order)))
    ax.set_xticklabels(category_order, rotation=20, ha="right")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[:n_models], labels[:n_models], title="Model", frameon=False)
    sns.despine(ax=ax)

def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _to_tensor(
    X: np.ndarray,
    y: Optional[np.ndarray] = None,
    device: Optional[torch.device] = None,
):
    device = device or _get_device()
    X_t = torch.as_tensor(X, dtype=torch.float32, device=device)
    y_t = None if y is None else torch.as_tensor(y, dtype=torch.long, device=device)
    return X_t, y_t


def _standardize_fit(X: np.ndarray):
    mean = np.asarray(X, dtype=np.float64).mean(axis=0, keepdims=True)
    std = np.asarray(X, dtype=np.float64).std(axis=0, keepdims=True)
    std = np.where(std == 0, 1.0, std)
    return mean, std


def _standardize_apply(X: np.ndarray, mean: np.ndarray, std: np.ndarray):
    return (np.asarray(X, dtype=np.float64) - mean) / std


def _train_one(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: Optional[np.ndarray],
    y_val: Optional[np.ndarray],
    n_classes: int,
    hidden: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.1,
    batch_size: int = 2156,
    max_epochs: int = 500,
    early_stopping: bool = True,
    patience: int = 50,
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, float]:
    device = device or _get_device()

    mean, std = _standardize_fit(X_tr)
    X_trs = _standardize_apply(X_tr, mean, std)
    X_vs = None if X_val is None else _standardize_apply(X_val, mean, std)

    Xtr_t, ytr_t = _to_tensor(X_trs, y_tr, device)
    train_loader = DataLoader(
        TensorDataset(Xtr_t, ytr_t),
        batch_size=batch_size,
        shuffle=True,
    )

    if X_val is not None and y_val is not None:
        Xval_t, yval_t = _to_tensor(X_vs, y_val, device)
        val_loader = DataLoader(
            TensorDataset(Xval_t, yval_t),
            batch_size=batch_size,
            shuffle=False,
        )
    else:
        val_loader = None

    model = MLP(in_dim=X_tr.shape[1], hidden=hidden, out_dim=n_classes, dropout=dropout).to(device)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = np.inf
    best_state = None
    no_improve = 0
    start = time.time()

    for _ in range(max_epochs):
        model.train()
        for xb, yb in train_loader:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

        if val_loader is not None:
            model.eval()
            val_loss, n = 0.0, 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    val_loss += loss_fn(model(xb), yb).item() * xb.size(0)
                    n += xb.size(0)
            val_loss /= max(n, 1)

            if val_loss + 1e-7 < best_val:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
            if early_stopping and no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.mean_ = mean
    model.std_ = std
    return model, time.time() - start

def _evaluate_probs(
    y_true: np.ndarray,
    proba: np.ndarray,
    classes_: np.ndarray,
) -> Dict[str, float]:
    y_pred = classes_[np.argmax(proba, axis=1)]
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    try:
        auc = (
            roc_auc_score(y_true, proba, multi_class="ovr")
            if proba.shape[1] > 2
            else roc_auc_score(y_true, proba[:, 1])
        )
    except Exception:
        auc = np.nan
    return {"accuracy": acc, "f1_macro": f1, "roc_auc_ovr": auc}


#── Exported functions ──────────────────────────────────────────────────────────

def plot_grouped_boxplot(
    results,
    section,
    metric="test_f1_macro",
    category_order=None,
    model_order=None,
    palette=None,
    ylabel=None,
    title=None,
    show_points=True,
    ax=None,
):
    """Grouped boxplot: x = category (e.g. Omics, +SNP, +PRS...), hue = model
    architecture (e.g. linear vs nn vs encoder), one box per (category, model).
 
    results : the flat {section}_{model} dict described in the module docstring
    section : "single" or "integration"
    metric  : e.g. "test_f1_macro", "test_accuracy", "test_roc_auc_ovr"
    """
    df = _long_format(results, section, metric)
    category_order = category_order or _default_category_order(results, section)
    model_order = model_order or _default_model_order(results, section)
 
    if ax is None:
        _, ax = plt.subplots(figsize=(max(6, 1.3 * len(category_order)), 5))
 
    sns.boxplot(
        data=df, x="category", y="value", hue="model",
        order=category_order, hue_order=model_order,
        palette=palette, ax=ax, showfliers=not show_points,
        width=0.7, linewidth=1.2,
    )
    if show_points:
        sns.stripplot(
            data=df, x="category", y="value", hue="model",
            order=category_order, hue_order=model_order,
            dodge=True, ax=ax, size=3.5, palette=["0.25"] * len(model_order),
            alpha=0.7, legend=False,
        )
    _finish_axes(ax, category_order, len(model_order), ylabel, metric, title)
    return ax
 
 
def plot_grouped_barplot(
    results,
    section,
    metric="test_f1_macro",
    category_order=None,
    model_order=None,
    palette=None,
    ylabel=None,
    title=None,
    show_points=True,
    err_type="se",  # "se", "sd", or "ci"
    ax=None,
):
    """Grouped bar plot (mean +/- error), same grouping as plot_grouped_boxplot."""
    df = _long_format(results, section, metric)
    category_order = category_order or _default_category_order(results, section)
    model_order = model_order or _default_model_order(results, section)
 
    errorbar = {"se": ("se", 1), "sd": "sd", "ci": ("ci", 95)}[err_type]
 
    if ax is None:
        _, ax = plt.subplots(figsize=(max(6, 1.3 * len(category_order)), 5))
 
    sns.barplot(
        data=df, x="category", y="value", hue="model",
        order=category_order, hue_order=model_order,
        palette=palette, ax=ax, errorbar=errorbar,
        capsize=0.08, err_kws={"linewidth": 1.2, "color": "0.2"},
    )
    if show_points:
        sns.stripplot(
            data=df, x="category", y="value", hue="model",
            order=category_order, hue_order=model_order,
            dodge=True, ax=ax, size=3.5, palette=["0.25"] * len(model_order),
            alpha=0.7, legend=False,
        )
    _finish_axes(ax, category_order, len(model_order), ylabel, metric, title)
    return ax

def cv_dict_to_excel(results_dict, column_name, filepath=None):
    """
    Creates or updates an Excel workbook with one sheet per metric, where each row is a model/feature set and each column is a named experiment run.
    Cell values are formatted as "mean ± std" (rounded to 2 d.p.).

    Parameters
    ----------
    results_dict : dict
        Nested dict where outer keys are row labels (e.g. model/feature names)
        and inner keys are metric names mapping to lists of per-fold scores.
    column_name : str
        Header for the new column being added (e.g. the experiment name).
    filepath : str or Path, optional
        Path to an existing or target Excel file.
        Defaults to 'results.xlsx' in the current directory.

    Returns
    -------
    Path
        The path of the written Excel file.
    """
    filepath = Path(filepath) if filepath else Path("results.xlsx")

    # Derive inner keys from the first outer entry
    first_outer = next(iter(results_dict))
    inner_keys = list(results_dict[first_outer].keys())

    # ── Compute mean ± std for every (outer_key, metric) pair ──────────────
    summary = {}
    for outer_key, metrics in results_dict.items():
        summary[outer_key] = {}
        for inner_key, values in metrics.items():
            arr = np.array(values, dtype=float)
            n_valid = int(np.sum(~np.isnan(arr)))

            if n_valid == 0:
                summary[outer_key][inner_key] = "N/A"
            else:
                mean_val = np.nanmean(arr)
                # ddof=1 (sample std); if only one valid value std defaults to 0
                std_val = np.nanstd(arr, ddof=1) if n_valid > 1 else 0.0
                summary[outer_key][inner_key] = f"{mean_val:.2f} ± {std_val:.2f}"

    # ── Load existing sheets (if the file already exists) ──────────────────
    existing_sheets = {}
    if filepath.exists():
        existing_sheets = pd.read_excel(filepath, sheet_name=None, index_col=0)

    # ── Write / update one sheet per inner key ─────────────────────────────
    with pd.ExcelWriter(filepath, engine="openpyxl") as writer:
        for inner_key in inner_keys:
            new_col = pd.Series(
                {outer_key: summary[outer_key][inner_key] for outer_key in results_dict},
                name=column_name,
            )

            if inner_key in existing_sheets:
                df = existing_sheets[inner_key].copy()
                df[column_name] = new_col  # pandas aligns on index
            else:
                df = pd.DataFrame({column_name: new_col})

            df.index.name = None
            sheet_name = inner_key[:31]  # Excel sheet-name limit
            df.to_excel(writer, sheet_name=sheet_name)

    print(f"Results written to '{filepath}'")
    return filepath

def metric_table(
    results: dict,
    metric: str,
    decimals: int = 3,
    sort_by_mean: bool = False,
    descending: bool = True,
    tablefmt: str = "github",
) -> str:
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
        rows.sort(
            key=lambda r: (r[1] if not np.isnan(r[1]) else -np.inf),
            reverse=descending,
        )

    display_rows = [(k, f) for (k, _, __, f) in rows]

    try:
        from tabulate import tabulate
        return tabulate(display_rows, headers=["Key", metric], tablefmt=tablefmt)
    except Exception:
        width_key = max(len("Key"), *(len(r[0]) for r in display_rows))
        header = f"{'Key'.ljust(width_key)} | {metric}"
        sep = f"{'-' * width_key}-+-{'-' * len(metric)}"
        body = "\n".join(f"{k.ljust(width_key)} | {v}" for k, v in display_rows)
        return f"{header}\n{sep}\n{body}"



def train_linear_classifier_multi(
    data_dict,
    test_size=0.2,
    random_state=42,
    cv_splits=5,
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
        Assumes same sample order across modalities (same patients in the same order).
    test_size : float
    random_state : int
    cv_splits : int
    save_path : str or Path or None
        If provided, saves the CV scores dict as JSON.

    Returns
    -------
    cv_scores_by_mod : dict
        {"Mod name": cv_scores_dict, ...} where cv_scores_dict is the output of
        sklearn.model_selection.cross_validate (arrays converted to lists).
    """
    # Pick a reference modality to define the splits
    first_key = next(iter(data_dict))
    y_ref = np.asarray(data_dict[first_key]["y"])

    # Fixed CV folds shared across modalities
    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    cv_splits_list = list(skf.split(np.zeros_like(y_ref), y_ref))

    # Fixed pipeline: C=1 (sklearn default)
    model = Pipeline(steps=[
        ("clf", LogisticRegression(C=1.0, solver="liblinear", max_iter=1000))
    ])

    scoring = {
        "accuracy": "accuracy",
        "f1_macro": "f1_macro",
        "roc_auc_ovr": "roc_auc_ovr",
    }

    def to_serializable_cv(cv_dict):
        return {
            k: v.tolist() if hasattr(v, "tolist") else v
            for k, v in cv_dict.items()
        }

    cv_scores_by_mod = {}

    for mod_name, payload in data_dict.items():
        X = np.asarray(payload["X"])
        y = np.asarray(payload["y"])

        if len(y) != len(y_ref):
            raise ValueError(f"Modality {mod_name}: y length differs from reference.")
        if not np.array_equal(y, y_ref):
            raise ValueError(f"Modality {mod_name}: y differs from reference ordering/values.")

        cv_res = cross_validate(
            model,
            X, y,
            cv=cv_splits_list,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False,
        )
        cv_scores_by_mod[mod_name] = to_serializable_cv(cv_res)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with save_path.open("w") as f:
            json.dump(cv_scores_by_mod, f, indent=2)

    return cv_scores_by_mod



def train_torch_two_layer_classifier_multi(
    data_dict,
    test_size: float = 0.2,
    random_state: int = 42,
    cv_splits: int = 5,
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
    save_path : str | Path | None
        If provided, saves the CV scores dict as JSON.

    Returns
    -------
    cv_scores_by_mod : dict
        {"Mod name": {"fit_time": [...], "score_time": [...],
                      "test_accuracy": [...], "test_f1_macro": [...],
                      "test_roc_auc_ovr": [...]}, ...}
    """
    first_key = next(iter(data_dict))
    y_ref = np.asarray(data_dict[first_key]["y"])

    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    cv_splits_list = list(skf.split(np.zeros_like(y_ref), y_ref))

    device = _get_device()

    def eval_on_val(model, X_val, y_val, n_classes: int):
        mean, std = model.mean_, model.std_
        X_val_s = _standardize_apply(X_val, mean, std)
        X_val_t, _ = _to_tensor(X_val_s, None, device)
        loader = DataLoader(TensorDataset(X_val_t), batch_size=128, shuffle=False)
        probs = []
        model.eval()
        with torch.no_grad():
            for (xb,) in loader:
                probs.append(torch.softmax(model(xb), dim=1).cpu().numpy())
        proba = np.vstack(probs)
        return _evaluate_probs(y_val, proba, classes_=np.arange(n_classes))

    def to_serializable_cv(cv_dict):
        return {
            k: v.tolist() if hasattr(v, "tolist") else v
            for k, v in cv_dict.items()
        }

    cv_scores_by_mod = {}

    for mod_name, payload in data_dict.items():
        X = np.asarray(payload["X"], dtype=np.float32)
        y = np.asarray(payload["y"])

        le = LabelEncoder()
        y = le.fit_transform(y)
        n_classes = len(le.classes_)

        fit_times, score_times = [], []
        test_accuracy, test_f1_macro, test_roc_auc_ovr = [], [], []

        for tr_idx, val_idx in cv_splits_list:
            X_tr, X_val = X[tr_idx], X[val_idx]
            y_tr, y_val = y[tr_idx], y[val_idx]

            model, fit_time = _train_one(
                X_tr,
                y_tr,
                X_val,
                y_val,
                n_classes=n_classes,
                hidden=_MLP_CFG["hidden"],
                lr=_MLP_CFG["lr"],
                weight_decay=_MLP_CFG["weight_decay"],
                dropout=_MLP_CFG["dropout"],
                early_stopping=True,
                patience=5,
                batch_size=64,
                device=device,
            )

            start_s = time.time()
            metrics = eval_on_val(model, X_val, y_val, n_classes=n_classes)
            score_time = time.time() - start_s

            test_accuracy.append(metrics["accuracy"])
            test_f1_macro.append(metrics["f1_macro"])
            test_roc_auc_ovr.append(metrics["roc_auc_ovr"])
            fit_times.append(fit_time)
            score_times.append(score_time)

        cv_scores_by_mod[mod_name] = to_serializable_cv(
            {
                "fit_time": np.array(fit_times),
                "score_time": np.array(score_times),
                "test_accuracy": np.array(test_accuracy),
                "test_f1_macro": np.array(test_f1_macro),
                "test_roc_auc_ovr": np.array(test_roc_auc_ovr),
            }
        )

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with save_path.open("w") as f:
            json.dump(cv_scores_by_mod, f, indent=2)

    return cv_scores_by_mod



def train_mme_classifier_multi(
    data_dict,
    test_size=0.2,
    random_state=42,
    cv_splits=5,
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
    print(f"Using device : {device}")

    # ── Inner helpers ───────────────────────────────────────────────────────
    def _build_model(cfg):
        return MultiOmicEncoder(
            input_dims=input_dims,
            view_embedding_dim=cfg["view_emb"],
            hidden_dim=cfg["hidden"],
            n_classes=n_classes,
            dropout=cfg["dropout"],
        ).to(device)

    def _make_tensors(X_views):
        tensors, scalers = [], {}
        for name, X in X_views.items():
            mean, std = _standardize_fit(X)
            X_s = _standardize_apply(X, mean, std)
            scalers[name] = (mean, std)
            tensors.append(torch.as_tensor(X_s, dtype=torch.float32))
        return tensors, scalers

    def _apply_scalers(X_views, scalers):
        return [
            torch.as_tensor(
                _standardize_apply(X_views[name], *scalers[name]),
                dtype=torch.float32,
            )
            for name in view_names
        ]

    def _batch_to_dict(x_views_batch):
        return {name: x_views_batch[i].to(device) for i, name in enumerate(view_names)}

    def _train_one_mme(
        X_tr_views,
        y_tr,
        X_va_views,
        y_va,
        cfg,
        patience=5,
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
        optimizer = optim.Adam(
            model.parameters(),
            lr=cfg["lr"],
            weight_decay=cfg["weight_decay"],
        )
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)

        best_state, best_val, bad = None, float("inf"), 0

        for _ in range(max_epochs):
            model.train()
            for batch in train_loader:
                *x_views, yb = batch
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(_batch_to_dict(x_views)), yb.to(device))
                loss.backward()
                optimizer.step()
                scheduler.step()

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

    # ── 1) Prepare data ─────────────────────────────────────────────────────
    result = {}

    for exp_name, entry in data_dict.items():
        print(f"\n{'=' * 50}")
        print(f"Running experiment: {exp_name}")
        print(f"{'=' * 50}")

        X_list = entry["X"]
        y_raw = entry["y"]

        le = LabelEncoder()
        y_enc = le.fit_transform(np.asarray(y_raw))
        n_classes = len(le.classes_)

        view_names_auto = [f"View_{i}" for i in range(len(X_list))]
        X_by_view = {name: np.asarray(X) for name, X in zip(view_names_auto, X_list)}
        input_dims = {name: X.shape[1] for name, X in X_by_view.items()}
        view_names = list(input_dims.keys())

        # ── 2) CV splits ────────────────────────────────────────────────────
        skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
        cv_splits_list = list(skf.split(np.zeros(len(y_enc)), y_enc))

        # ── 3) CV loop ──────────────────────────────────────────────────────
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

            model, fit_time = _train_one_mme(X_tr_views, y_tr, X_va_views, y_va, _MME_CFG)
            acc, f1, roc, score_time = _evaluate(model, X_va_views, y_va)

            scores["fit_time"].append(fit_time)
            scores["score_time"].append(score_time)
            scores["test_accuracy"].append(acc)
            scores["test_f1_macro"].append(f1)
            scores["test_roc_auc_ovr"].append(roc)

            print(f"acc={acc:.3f}  f1={f1:.3f}  roc_auc={roc:.3f}")

        result[exp_name] = scores

    # ── 4) Save (optional) ──────────────────────────────────────────────────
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



def barplot_from_cv_dicts(
    results: Union[List[Dict[str, np.ndarray]], Dict[str, Dict[str, np.ndarray]]],
    key: str,
    labels: Optional[List[str]] = None,
    title: Optional[str] = None,
    ylabel: Optional[str] = None,
    show_points: bool = True,
    figsize: Tuple[float, float] = (7, 5),
    palette: Optional[Union[str, list]] = wes.Darjeeling2_5.hex_colors,
    y_min: float = 0.5,
    errorbar: Union[str, tuple] = "sd",
    capsize: float = 0.12,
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
        Error bar type passed to seaborn.
    capsize : float, default 0.12
        Width of the error bar caps.

    Returns
    -------
    ax : matplotlib.axes.Axes
    df_long : pd.DataFrame
    """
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
            labels_in = [f"Run {i + 1}" for i in range(len(dicts))]
    else:
        raise TypeError("results must be a list of dicts or a dict[label->dict].")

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

    current_top = ax.get_ylim()[1]
    ax.set_ylim(y_min, current_top)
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
    df_long : pd.DataFrame
    """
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
            labels_in = [f"Run {i + 1}" for i in range(len(dicts))]
    else:
        raise TypeError("results must be a list of dicts or a dict[label->dict].")

    rows = []
    for lbl, d in zip(labels_in, dicts):
        if key not in d:
            warnings.warn(f"Key '{key}' not found in results for '{lbl}'; skipping.", RuntimeWarning)
            continue
        vals = np.asarray(d[key]).ravel()
        vals = vals[~np.isnan(vals)]
        for v in vals:
            rows.append({"label": lbl, "value": float(v)})

    df_long = pd.DataFrame(rows)
    if df_long.empty:
        raise ValueError(f"No data to plot for key '{key}'. Check your inputs.")

    plt.figure(figsize=figsize)
    ax = sns.boxplot(data=df_long, x="label", y="value", hue="label", palette=palette)
    if show_points:
        sns.stripplot(
            data=df_long,
            x="label",
            y="value",
            color="k",
            alpha=0.5,
            size=3,
            jitter=0.15,
        )

    ax.set_xlabel("")
    ax.set_ylabel(ylabel if ylabel is not None else key)
    if title:
        ax.set_title(title)

    plt.xticks(rotation=20)
    sns.despine()
    plt.tight_layout()

    return ax, df_long

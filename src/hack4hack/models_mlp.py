"""PyTorch Tabular Residual MLP with strictly in-fold quantile-normal scaling and multi-seed averaging."""

from __future__ import annotations

import copy
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from hack4hack.config import RANDOM_STATE, VALID_LABELS
from hack4hack.cv_utils import FoldEvalMetrics, evaluate_oof_folds
from hack4hack.models_tabular import compute_metrics


class ResBlockMLP(nn.Module):
    """Pre-norm residual MLP block with SiLU activation and dropout."""

    def __init__(self, dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout * 0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class TabularResMLP(nn.Module):
    """Tabular Residual Network for continuous physics + healthy-residual features."""

    def __init__(self, in_dim: int, hidden_dim: int = 256, num_classes: int = 5, dropout: float = 0.25) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
        )
        self.res1 = ResBlockMLP(hidden_dim, dropout=dropout)
        self.res2 = ResBlockMLP(hidden_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.res1(h)
        h = self.res2(h)
        return self.head(h)


def _fit_transform_fold_neural(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit QuantileTransformer + StandardScaler strictly on X_tr."""
    n_q = min(1000, max(10, len(X_tr) // 4))
    qt = QuantileTransformer(n_quantiles=n_q, output_distribution="normal", subsample=min(10000, len(X_tr)), random_state=seed)
    sc = StandardScaler()

    X_tr_q = sc.fit_transform(qt.fit_transform(X_tr)).astype(np.float32)
    X_va_q = sc.transform(qt.transform(X_va)).astype(np.float32)
    X_te_q = sc.transform(qt.transform(X_te)).astype(np.float32)

    X_tr_q = np.clip(np.nan_to_num(X_tr_q, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0)
    X_va_q = np.clip(np.nan_to_num(X_va_q, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0)
    X_te_q = np.clip(np.nan_to_num(X_te_q, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0)
    return X_tr_q, X_va_q, X_te_q


def run_tabular_resmlp_cv(
    fold_mats: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    y_idx: np.ndarray,
    seeds: Sequence[int] = (42, 1042, 2042, 3042, 4042),
    epochs: int = 40,
    batch_size: int = 256,
    lr: float = 2e-3,
    hidden_dim: int = 256,
    dropout: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, FoldEvalMetrics]:
    """Train 5-fold TabularResMLP averaged over multiple random seeds on GPU/CPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_train = len(y_idx)
    n_test = fold_mats[0][2].shape[0]
    n_classes = len(VALID_LABELS)

    # Pre-scale each fold once (deterministic given RANDOM_STATE)
    scaled_folds = [
        _fit_transform_fold_neural(X_tr, X_va, X_te, seed=RANDOM_STATE + f_id)
        for f_id, (X_tr, X_va, X_te) in enumerate(fold_mats)
    ]

    oof_accum = np.zeros((n_train, n_classes), dtype=np.float64)
    test_accum = np.zeros((n_test, n_classes), dtype=np.float64)

    for seed in seeds:
        oof_s = np.zeros((n_train, n_classes), dtype=np.float64)
        test_s = np.zeros((n_test, n_classes), dtype=np.float64)

        for fold_id, ((X_tr_s, X_va_s, X_te_s), (tr_idx, va_idx)) in enumerate(
            zip(scaled_folds, splits, strict=True)
        ):
            torch.manual_seed(int(seed) + fold_id)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed) + fold_id)

            y_tr = y_idx[tr_idx]
            y_va = y_idx[va_idx]
            counts = np.bincount(y_tr, minlength=n_classes).astype(np.float32)
            cls_w = len(y_tr) / (n_classes * np.maximum(counts, 1.0))
            cls_w_t = torch.tensor(cls_w, dtype=torch.float32, device=device)

            tr_ds = TensorDataset(torch.from_numpy(X_tr_s), torch.from_numpy(y_tr.astype(np.int64)))
            tr_loader = DataLoader(tr_ds, batch_size=min(batch_size, len(tr_ds)), shuffle=True)

            X_va_t = torch.from_numpy(X_va_s).to(device)
            X_te_t = torch.from_numpy(X_te_s).to(device)

            model = TabularResMLP(in_dim=X_tr_s.shape[1], hidden_dim=hidden_dim, num_classes=n_classes, dropout=dropout).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
            criterion = nn.CrossEntropyLoss(weight=cls_w_t, label_smoothing=0.03)

            best_f1 = -1.0
            best_loss = float("inf")
            best_state = copy.deepcopy(model.state_dict())

            for _ in range(epochs):
                model.train()
                for xb, yb in tr_loader:
                    xb = xb.to(device)
                    yb = yb.to(device)
                    opt.zero_grad(set_to_none=True)
                    logits = model(xb)
                    loss = criterion(logits, yb)
                    loss.backward()
                    opt.step()
                sched.step()

                model.eval()
                with torch.no_grad():
                    va_logits = model(X_va_t)
                    va_loss = float(criterion(va_logits, torch.from_numpy(y_va.astype(np.int64)).to(device)).item())
                    va_probs = torch.softmax(va_logits, dim=1).cpu().numpy()
                va_f1, _ = compute_metrics(y_va, va_probs)
                if va_f1 > best_f1 + 1e-6 or (abs(va_f1 - best_f1) <= 1e-6 and va_loss < best_loss):
                    best_f1 = va_f1
                    best_loss = va_loss
                    best_state = copy.deepcopy(model.state_dict())

            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                oof_s[va_idx] = torch.softmax(model(X_va_t), dim=1).cpu().numpy()
                test_s += torch.softmax(model(X_te_t), dim=1).cpu().numpy() / len(splits)

        oof_accum += oof_s
        test_accum += test_s

    oof_avg = oof_accum / float(len(seeds))
    test_avg = test_accum / float(len(seeds))
    metrics = evaluate_oof_folds(y_idx, oof_avg, splits)
    return oof_avg, test_avg, metrics

"""
Evaluation metrics —— matches the exact formulas from the user's reference
DataLoader/StandardScaler/metrics utility file, so results are directly
comparable to that codebase's convention.

Key convention (same as the reference):
  - mask_value=0: entries where the ground truth is <= 0 are excluded
    before computing MAE/RMSE/MAPE. This is standard practice for these
    traffic datasets, where 0 typically marks a missing/invalid sensor
    reading rather than a genuine "zero traffic" observation. Without
    this mask, MAPE in particular would blow up (division by ~0).
  - Metrics must be computed on REAL-unit (inverse-normalized) values,
    not the z-score-normalized values used internally during training --
    otherwise the numbers aren't comparable to literature or to your
    earlier ablation results (MAE=14.85 etc. are real-unit numbers).
"""

import torch


def MAE_torch(pred, true, mask_value=None):
    if mask_value is not None:
        mask = torch.gt(true, mask_value)
        pred = torch.masked_select(pred, mask)
        true = torch.masked_select(true, mask)
    return torch.mean(torch.abs(true - pred))


def MAPE_torch(pred, true, mask_value=None):
    if mask_value is not None:
        mask = torch.gt(true, mask_value)
        pred = torch.masked_select(pred, mask)
        true = torch.masked_select(true, mask)
    return torch.mean(torch.abs(torch.div((true - pred), true)))


def RMSE_torch(pred, true, mask_value=None):
    if mask_value is not None:
        mask = torch.gt(true, mask_value)
        pred = torch.masked_select(pred, mask)
        true = torch.masked_select(true, mask)
    return torch.sqrt(torch.mean((pred - true) ** 2))


def WMAPE_torch(pred, true, mask_value=None):
    if mask_value is not None:
        mask = torch.gt(true, mask_value)
        pred = torch.masked_select(pred, mask)
        true = torch.masked_select(true, mask)
    loss = torch.sum(torch.abs(pred - true)) / torch.sum(torch.abs(true))
    return loss


def metric(pred, real, mask_value=0.0):
    """
    Returns (mae, mape, rmse, wmape) as plain Python floats.
    mape/wmape are fractions (e.g. 0.0969), not pre-multiplied by 100 --
    multiply by 100 yourself when displaying as a percentage, same as the
    reference convention.
    """
    mae = MAE_torch(pred, real, mask_value).item()
    mape = MAPE_torch(pred, real, mask_value).item()
    wmape = WMAPE_torch(pred, real, mask_value).item()
    rmse = RMSE_torch(pred, real, mask_value).item()
    return mae, mape, rmse, wmape

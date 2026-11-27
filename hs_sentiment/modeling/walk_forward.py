"""Rigorous leakage-free expanding-window walk-forward validation and n+1 price prediction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from hs_sentiment.config import DEFAULT_TX_COST_BPS
from hs_sentiment.features.feature_engineering import MODEL_FEATURE_COLUMNS
from hs_sentiment.models import ValidationMetrics


@dataclass
class WalkForwardResult:
    """Detailed out-of-sample backtest trace and live n+1 forecast."""

    oos_df: pd.DataFrame
    metrics: ValidationMetrics
    predicted_next_price: float
    predicted_return_pct: float
    ci_low: float
    ci_high: float
    feature_weights: Dict[str, float]


def _build_ridge() -> Pipeline:
    return Pipeline([("scaler", RobustScaler()), ("ridge", Ridge(alpha=25.0))])


def _build_hgbr() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_depth=3,
        min_samples_leaf=8,
        learning_rate=0.05,
        max_iter=50,
        l2_regularization=2.0,
        random_state=42,
    )


def run_walk_forward_prediction(
    aligned_df: pd.DataFrame,
    tx_cost_bps: float = DEFAULT_TX_COST_BPS,
    retrain_every: int = 5,
    bars_per_year: int = 252 * 6,
) -> WalkForwardResult:
    df = aligned_df.copy()
    feat_cols = [c for c in MODEL_FEATURE_COLUMNS if c in df.columns]
    clean = df.dropna(subset=feat_cols).copy()

    known_mask = clean["target_next_log_ret"].notna()
    trainable = clean[known_mask].copy()
    live_row = clean.iloc[[-1]].copy()

    if len(trainable) < 30:
        raise ValueError(f"Insufficient aligned bars ({len(trainable)}) for walk-forward validation.")

    X_all = trainable[feat_cols].to_numpy(dtype=float)
    y_all = trainable["target_next_log_ret"].to_numpy(dtype=float)
    closes = trainable["close"].to_numpy(dtype=float)
    next_closes = trainable["target_next_close"].to_numpy(dtype=float)
    timestamps = trainable.index

    min_train = max(25, int(0.45 * len(trainable)))

    oos_records: List[dict] = []
    ridge_model = _build_ridge()
    hgbr_model = _build_hgbr()
    last_fit_idx = -1

    for t in range(min_train, len(trainable)):
        if last_fit_idx == -1 or (t - last_fit_idx) >= retrain_every:
            X_train = X_all[:t]
            y_train = y_all[:t]
            lo, hi = np.quantile(y_train, [0.02, 0.98])
            y_train_w = np.clip(y_train, lo, hi)
            ridge_model.fit(X_train, y_train_w)
            hgbr_model.fit(X_train, y_train_w)
            last_fit_idx = t

        x_cur = X_all[t : t + 1]
        pred_r_ridge = float(ridge_model.predict(x_cur)[0])
        pred_r_hgbr = float(hgbr_model.predict(x_cur)[0])
        pred_r = float(np.clip(0.55 * pred_r_ridge + 0.45 * pred_r_hgbr, -0.06, 0.06))

        cur_p = float(closes[t])
        pred_p = cur_p * float(np.exp(pred_r))
        actual_p = float(next_closes[t])
        actual_r = float(y_all[t])

        oos_records.append(
            {
                "timestamp_utc": timestamps[t],
                "actual_close": cur_p,
                "actual_next_close": actual_p,
                "pred_next_close": pred_p,
                "pred_ret": pred_r,
                "actual_ret": actual_r,
            }
        )

    oos_df = pd.DataFrame(oos_records).set_index("timestamp_utc")

    err = oos_df["pred_next_close"] - oos_df["actual_next_close"]
    rw_err = oos_df["actual_close"] - oos_df["actual_next_close"]
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    rw_rmse = float(np.sqrt(np.mean(rw_err**2)))
    mape = float(np.mean(np.abs(err) / oos_df["actual_next_close"]) * 100.0)
    rmse_skill = float(1.0 - rmse / max(rw_rmse, 1e-9))

    pred_dir = np.sign(oos_df["pred_ret"])
    act_dir = np.sign(oos_df["actual_ret"])
    nonzero = act_dir != 0
    dir_acc = float(np.mean(pred_dir[nonzero] == act_dir[nonzero]) * 100.0) if nonzero.sum() > 0 else 50.0

    cost_rate = tx_cost_bps / 10000.0
    pos = np.where(oos_df["pred_ret"] > 0.0003, 1.0, np.where(oos_df["pred_ret"] < -0.0003, -1.0, 0.0))
    turnover = np.abs(np.diff(pos, prepend=0.0))
    strat_log_ret = pos * oos_df["actual_ret"].to_numpy() - turnover * cost_rate
    bh_log_ret = oos_df["actual_ret"].to_numpy()

    oos_df["position"] = pos
    oos_df["strat_ret"] = strat_log_ret
    oos_df["bh_ret"] = bh_log_ret
    oos_df["strat_equity"] = np.exp(np.cumsum(strat_log_ret))
    oos_df["bh_equity"] = np.exp(np.cumsum(bh_log_ret))

    strat_std = float(np.std(strat_log_ret, ddof=1)) if len(strat_log_ret) > 1 else 0.0
    sharpe = float((np.mean(strat_log_ret) / strat_std) * np.sqrt(bars_per_year)) if strat_std > 1e-9 else 0.0

    peak = np.maximum.accumulate(oos_df["strat_equity"].to_numpy())
    dd = (oos_df["strat_equity"].to_numpy() - peak) / peak
    max_dd_pct = float(np.min(dd) * 100.0)

    strat_total_ret = float((oos_df["strat_equity"].iloc[-1] - 1.0) * 100.0)
    bh_total_ret = float((oos_df["bh_equity"].iloc[-1] - 1.0) * 100.0)

    metrics = ValidationMetrics(
        n_oos_samples=len(oos_df),
        mae_price=round(mae, 4),
        rmse_price=round(rmse, 4),
        mape_pct=round(mape, 3),
        rw_rmse_price=round(rw_rmse, 4),
        rmse_skill_vs_rw=round(rmse_skill, 4),
        directional_accuracy_pct=round(dir_acc, 2),
        strategy_sharpe=round(sharpe, 2),
        strategy_total_return_pct=round(strat_total_ret, 2),
        buy_hold_return_pct=round(bh_total_ret, 2),
        max_drawdown_pct=round(max_dd_pct, 2),
    )

    lo, hi = np.quantile(y_all, [0.02, 0.98])
    y_all_w = np.clip(y_all, lo, hi)
    ridge_final = _build_ridge().fit(X_all, y_all_w)
    hgbr_final = _build_hgbr().fit(X_all, y_all_w)

    X_live = live_row[feat_cols].to_numpy(dtype=float)
    pred_r_live = float(
        np.clip(
            0.55 * float(ridge_final.predict(X_live)[0]) + 0.45 * float(hgbr_final.predict(X_live)[0]),
            -0.06,
            0.06,
        )
    )
    current_price = float(live_row["close"].iloc[0])
    predicted_next_price = current_price * float(np.exp(pred_r_live))

    oos_ret_resid_std = float(np.std(oos_df["actual_ret"] - oos_df["pred_ret"], ddof=1))
    oos_ret_resid_std = max(oos_ret_resid_std, float(live_row["atr_pct"].iloc[0]) * 0.5)
    ci_low = predicted_next_price * float(np.exp(-1.28 * oos_ret_resid_std))
    ci_high = predicted_next_price * float(np.exp(1.28 * oos_ret_resid_std))

    coefs = ridge_final.named_steps["ridge"].coef_
    abs_sum = float(np.sum(np.abs(coefs))) + 1e-9
    feature_weights = {
        col: round(float(abs(c) / abs_sum), 4)
        for col, c in sorted(zip(feat_cols, coefs), key=lambda kv: abs(kv[1]), reverse=True)
    }

    return WalkForwardResult(
        oos_df=oos_df,
        metrics=metrics,
        predicted_next_price=round(predicted_next_price, 4),
        predicted_return_pct=round((np.exp(pred_r_live) - 1.0) * 100.0, 3),
        ci_low=round(ci_low, 4),
        ci_high=round(ci_high, 4),
        feature_weights=feature_weights,
    )

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover
    XGBRegressor = None


def _build_model(model_name: str):
    if model_name == "Random Forest":
        return RandomForestRegressor(n_estimators=500, random_state=42)
    if model_name == "XGBoost":
        if XGBRegressor is None:
            raise ImportError("XGBoost가 설치되지 않았습니다. requirements.txt를 설치해주세요.")
        return XGBRegressor(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            objective="reg:squarederror",
        )
    raise ValueError("지원하지 않는 모델입니다.")


def _make_supervised(df: pd.DataFrame, n_lags: int = 3) -> Tuple[pd.DataFrame, List[str]]:
    out = df.copy().sort_values("year").reset_index(drop=True)

    for lag in range(1, n_lags + 1):
        out[f"lag_{lag}"] = out["extent"].shift(lag)

    out["rolling_mean_3"] = out["extent"].shift(1).rolling(3).mean()
    out["year_index"] = np.arange(len(out))

    out = out.dropna().reset_index(drop=True)
    feature_cols = ["year", "year_index", "rolling_mean_3"] + [f"lag_{lag}" for lag in range(1, n_lags + 1)]
    return out, feature_cols


def _time_order_split(df: pd.DataFrame, test_size: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < test_size < 1:
        raise ValueError("test_size는 0과 1 사이여야 합니다.")

    n_rows = len(df)
    n_test = max(1, int(round(n_rows * test_size)))
    n_train = n_rows - n_test

    if n_train < 2:
        raise ValueError("시계열 분할을 위해 학습 데이터가 너무 적습니다. test_size를 줄이거나 데이터를 늘려주세요.")

    train_df = df.iloc[:n_train].copy()
    test_df = df.iloc[n_train:].copy()
    return train_df, test_df


def train_evaluate_time_split(
    df: pd.DataFrame,
    model_name: str,
    test_size: float = 0.2,
    n_lags: int = 3,
) -> Dict[str, object]:
    """시간 순서 기반 분할로 모델 성능을 평가하고 전체 데이터로 재학습한다."""
    supervised_df, feature_cols = _make_supervised(df, n_lags=n_lags)
    if len(supervised_df) < 8:
        raise ValueError("파생 피처 생성 후 데이터가 부족합니다. 더 긴 시계열 데이터가 필요합니다.")

    train_df, test_df = _time_order_split(supervised_df, test_size=test_size)

    model_for_eval = _build_model(model_name)
    x_train = train_df[feature_cols].values
    y_train = train_df["extent"].values
    x_test = test_df[feature_cols].values
    y_test = test_df["extent"].values

    model_for_eval.fit(x_train, y_train)
    y_pred = model_for_eval.predict(x_test)

    metrics = {
        "r2": float(r2_score(y_test, y_pred)),
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
    }

    full_model = _build_model(model_name)
    full_model.fit(supervised_df[feature_cols].values, supervised_df["extent"].values)

    test_result = pd.DataFrame(
        {
            "year": test_df["year"].values,
            "actual_extent": y_test,
            "predicted_extent": y_pred,
        }
    )

    return {
        "model": full_model,
        "metrics": metrics,
        "feature_cols": feature_cols,
        "test_result": test_result,
        "history_df": df.sort_values("year").reset_index(drop=True),
    }


def forecast_next_years(
    model,
    history_df: pd.DataFrame,
    feature_cols: List[str],
    years: int = 10,
    n_lags: int = 3,
) -> pd.DataFrame:
    """학습된 모델과 최근 시계열 이력을 사용해 미래를 재귀적으로 예측한다."""
    if years < 1:
        raise ValueError("years는 1 이상이어야 합니다.")

    hist = history_df.sort_values("year").reset_index(drop=True).copy()
    if len(hist) < n_lags + 3:
        raise ValueError("미래 예측을 위한 과거 데이터가 부족합니다.")

    simulated_extents = hist["extent"].tolist()
    last_year = int(hist["year"].iloc[-1])
    future_rows = []

    for step in range(1, years + 1):
        target_year = last_year + step
        year_index = len(simulated_extents)

        lag_values = [simulated_extents[-lag] for lag in range(1, n_lags + 1)]
        rolling_mean_3 = float(np.mean(simulated_extents[-3:]))

        feature_row = {
            "year": target_year,
            "year_index": year_index,
            "rolling_mean_3": rolling_mean_3,
        }
        for lag in range(1, n_lags + 1):
            feature_row[f"lag_{lag}"] = lag_values[lag - 1]

        x_row = np.array([[feature_row[col] for col in feature_cols]])
        pred_extent = float(model.predict(x_row)[0])

        simulated_extents.append(pred_extent)
        future_rows.append({"year": target_year, "predicted_extent": pred_extent})

    return pd.DataFrame(future_rows)


def get_feature_importance(model, feature_cols: List[str]) -> pd.DataFrame:
    """트리 기반 모델의 Feature Importance를 DataFrame으로 반환한다."""
    if not hasattr(model, "feature_importances_"):
        return pd.DataFrame(columns=["feature", "importance"])

    importance = model.feature_importances_
    out = pd.DataFrame({"feature": feature_cols, "importance": importance})
    out = out.sort_values("importance", ascending=False).reset_index(drop=True)
    return out

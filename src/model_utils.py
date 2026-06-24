from typing import Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def _build_model(model_name: str):
    if model_name == "Linear Regression":
        return LinearRegression()
    if model_name == "Random Forest":
        return RandomForestRegressor(n_estimators=300, random_state=42)
    if model_name == "Gradient Boosting":
        return GradientBoostingRegressor(random_state=42)
    raise ValueError("지원하지 않는 모델입니다.")


def fit_model(df: pd.DataFrame, model_name: str):
    """전체 데이터를 사용해 모델을 학습한다."""
    model = _build_model(model_name)
    x = df[["year"]].values
    y = df["extent"].values
    model.fit(x, y)
    return model


def evaluate_model(df: pd.DataFrame, model_name: str, test_size: float = 0.2) -> Dict[str, float]:
    """학습/검증 분할로 기본 성능 지표를 계산한다."""
    model = _build_model(model_name)
    x = df[["year"]].values
    y = df["extent"].values

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=test_size, random_state=42)
    model.fit(x_train, y_train)
    pred = model.predict(x_test)

    return {
        "r2": float(r2_score(y_test, pred)),
        "mae": float(mean_absolute_error(y_test, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
    }


def forecast_next_years(model, start_year: int, years: int = 10) -> pd.DataFrame:
    """start_year부터 지정된 연수만큼 해빙 면적을 예측한다."""
    future_years = np.arange(start_year, start_year + years)
    future_pred = model.predict(future_years.reshape(-1, 1))

    return pd.DataFrame(
        {
            "year": future_years,
            "predicted_extent": future_pred,
        }
    )

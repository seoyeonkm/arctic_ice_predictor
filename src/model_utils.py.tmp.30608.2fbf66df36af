import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None


def build_model(model_name):
    """모델 이름에 맞는 회귀 모델을 반환한다."""
    if model_name == "Random Forest":
        # n_estimators: 결정 트리 개수, random_state: 재현성을 위한 난수 고정
        return RandomForestRegressor(n_estimators=100, random_state=42)
    if model_name == "XGBoost":
        if XGBRegressor is None:
            raise ImportError("XGBoost가 설치되지 않았습니다. pip install xgboost를 실행하세요.")
        return XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
    raise ValueError(f"지원하지 않는 모델입니다: {model_name}")


def make_lag_features(df, n_lags=3):
    """
    시계열 데이터에서 파생 변수(lag, 이동 평균)를 만든다.
    - lag_k: k년 전 해빙 면적 (과거 값을 현재 예측에 활용)
    - rolling_mean_3: 최근 3년 해빙 면적 평균
    - year_index: 시간 흐름을 나타내는 순서 번호
    """
    data = df.sort_values("year").reset_index(drop=True).copy()

    for k in range(1, n_lags + 1):
        data[f"lag_{k}"] = data["extent"].shift(k)

    data["rolling_mean_3"] = data["extent"].shift(1).rolling(3).mean()
    data["year_index"] = range(len(data))

    # lag 계산에 필요한 초기 행은 NaN이 생기므로 제거
    data = data.dropna().reset_index(drop=True)

    feature_cols = ["year", "year_index", "rolling_mean_3"] + [f"lag_{k}" for k in range(1, n_lags + 1)]
    return data, feature_cols


def train_evaluate_time_split(df, model_name, test_size=0.2, n_lags=3):
    """
    시계열 순서를 유지해 앞부분으로 학습하고 뒷부분으로 성능을 검증한다.
    검증 후 전체 데이터로 최종 모델을 다시 학습한다.
    """
    supervised_df, feature_cols = make_lag_features(df, n_lags=n_lags)

    if len(supervised_df) < 8:
        raise ValueError("데이터가 부족합니다. 더 많은 연도 데이터가 필요합니다.")

    # 시간 순서 분할 (랜덤 분할 X — 미래 데이터가 학습에 들어가면 안 됨)
    n_test = max(1, int(len(supervised_df) * test_size))
    n_train = len(supervised_df) - n_test

    train_df = supervised_df.iloc[:n_train]
    test_df = supervised_df.iloc[n_train:]

    X_train = train_df[feature_cols].values
    y_train = train_df["extent"].values
    X_test = test_df[feature_cols].values
    y_test = test_df["extent"].values

    # 검증용 학습
    eval_model = build_model(model_name)
    eval_model.fit(X_train, y_train)
    y_pred = eval_model.predict(X_test)

    metrics = {
        "r2": float(r2_score(y_test, y_pred)),
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
    }

    # 전체 데이터로 최종 모델 재학습
    final_model = build_model(model_name)
    final_model.fit(supervised_df[feature_cols].values, supervised_df["extent"].values)

    test_result = pd.DataFrame({
        "year": test_df["year"].values,
        "actual_extent": y_test,
        "predicted_extent": y_pred,
    })

    return {
        "model": final_model,
        "metrics": metrics,
        "feature_cols": feature_cols,
        "test_result": test_result,
        "history_df": df.sort_values("year").reset_index(drop=True),
    }


def forecast_next_years(model, history_df, feature_cols, years=10, n_lags=3):
    """
    학습된 모델로 미래를 재귀적으로 예측한다.
    예측한 값을 다음 해 예측의 입력(lag)으로 사용한다.
    """
    hist = history_df.sort_values("year").reset_index(drop=True).copy()
    extents = hist["extent"].tolist()
    last_year = int(hist["year"].iloc[-1])
    future_rows = []

    for step in range(1, years + 1):
        target_year = last_year + step
        year_index = len(extents)

        lag_values = [extents[-k] for k in range(1, n_lags + 1)]
        rolling_mean = float(np.mean(extents[-3:]))

        row = {"year": target_year, "year_index": year_index, "rolling_mean_3": rolling_mean}
        for k in range(1, n_lags + 1):
            row[f"lag_{k}"] = lag_values[k - 1]

        X = np.array([[row[col] for col in feature_cols]])
        pred = float(model.predict(X)[0])

        extents.append(pred)
        future_rows.append({"year": target_year, "predicted_extent": pred})

    return pd.DataFrame(future_rows)


def get_feature_importance(model, feature_cols):
    """트리 기반 모델에서 각 변수가 예측에 얼마나 기여하는지 수치로 반환한다."""
    if not hasattr(model, "feature_importances_"):
        return pd.DataFrame(columns=["feature", "importance"])

    result = pd.DataFrame({
        "feature": feature_cols,
        "importance": model.feature_importances_,
    })
    return result.sort_values("importance", ascending=False).reset_index(drop=True)

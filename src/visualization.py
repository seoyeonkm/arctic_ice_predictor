import pandas as pd
import plotly.graph_objects as go


def plot_historical(df: pd.DataFrame) -> go.Figure:
    """과거 해빙 면적 추이를 선 그래프로 표시한다."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["year"],
            y=df["extent"],
            mode="lines+markers",
            name="Historical",
        )
    )
    fig.update_layout(
        title="연도별 북극 해빙 면적 변화",
        xaxis_title="Year",
        yaxis_title="Sea Ice Extent (Million km²)",
        template="plotly_white",
    )
    return fig


def plot_forecast(df_hist: pd.DataFrame, df_future: pd.DataFrame) -> go.Figure:
    """과거 데이터와 미래 예측 결과를 함께 보여준다."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df_hist["year"],
            y=df_hist["extent"],
            mode="lines+markers",
            name="Historical",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df_future["year"],
            y=df_future["predicted_extent"],
            mode="lines+markers",
            name="Forecast",
            line={"dash": "dash"},
        )
    )
    fig.update_layout(
        title="과거 데이터 + 향후 예측",
        xaxis_title="Year",
        yaxis_title="Sea Ice Extent (Million km²)",
        template="plotly_white",
    )
    return fig


def plot_test_prediction(df_test_result: pd.DataFrame) -> go.Figure:
    """시간 순서 검증 구간에서 실제값과 예측값을 비교한다."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df_test_result["year"],
            y=df_test_result["actual_extent"],
            mode="lines+markers",
            name="Actual",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df_test_result["year"],
            y=df_test_result["predicted_extent"],
            mode="lines+markers",
            name="Predicted",
            line={"dash": "dot"},
        )
    )
    fig.update_layout(
        title="시간 순서 검증 구간: 실제값 vs 예측값",
        xaxis_title="Year",
        yaxis_title="Sea Ice Extent (Million km²)",
        template="plotly_white",
    )
    return fig


def plot_feature_importance(df_importance: pd.DataFrame) -> go.Figure:
    """모델 Feature Importance를 막대 그래프로 시각화한다."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=df_importance["feature"],
            y=df_importance["importance"],
            name="Importance",
        )
    )
    fig.update_layout(
        title="Feature Importance",
        xaxis_title="Feature",
        yaxis_title="Importance",
        template="plotly_white",
    )
    return fig

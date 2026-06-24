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

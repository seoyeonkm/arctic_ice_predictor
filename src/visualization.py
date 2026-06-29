import pandas as pd
import plotly.graph_objects as go


def plot_historical(df):
    """과거 해빙 면적 추이를 선 그래프로 표시한다."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["year"],
        y=df["extent"],
        mode="lines+markers",
        name="실제 데이터",
    ))
    fig.update_layout(
        title="연도별 북극 해빙 면적 변화",
        xaxis_title="연도",
        yaxis_title="해빙 면적 (백만 km²)",
        template="plotly_white",
    )
    return fig


def plot_forecast(df_hist, df_future):
    """과거 데이터와 미래 예측 결과를 함께 보여준다."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_hist["year"],
        y=df_hist["extent"],
        mode="lines+markers",
        name="실제 데이터",
    ))
    fig.add_trace(go.Scatter(
        x=df_future["year"],
        y=df_future["predicted_extent"],
        mode="lines+markers",
        name="예측",
        line={"dash": "dash"},
    ))
    fig.update_layout(
        title="과거 데이터 + 향후 예측",
        xaxis_title="연도",
        yaxis_title="해빙 면적 (백만 km²)",
        template="plotly_white",
    )
    return fig


def plot_test_prediction(df_test_result):
    """테스트 구간에서 실제값과 예측값을 비교한다."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_test_result["year"],
        y=df_test_result["actual_extent"],
        mode="lines+markers",
        name="실제값",
    ))
    fig.add_trace(go.Scatter(
        x=df_test_result["year"],
        y=df_test_result["predicted_extent"],
        mode="lines+markers",
        name="예측값",
        line={"dash": "dot"},
    ))
    fig.update_layout(
        title="테스트 구간: 실제값 vs 예측값",
        xaxis_title="연도",
        yaxis_title="해빙 면적 (백만 km²)",
        template="plotly_white",
    )
    return fig


def plot_feature_importance(df_importance):
    """각 변수가 예측에 얼마나 기여했는지 막대 그래프로 보여준다."""
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df_importance["feature"],
        y=df_importance["importance"],
        name="중요도",
    ))
    fig.update_layout(
        title="Feature Importance (변수 중요도)",
        xaxis_title="변수",
        yaxis_title="중요도",
        template="plotly_white",
    )
    return fig

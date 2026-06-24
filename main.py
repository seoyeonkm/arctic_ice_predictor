from pathlib import Path

import pandas as pd
import streamlit as st

from src.data_utils import load_csv_data, preprocess_data
from src.model_utils import evaluate_model, fit_model, forecast_next_years
from src.visualization import plot_forecast, plot_historical


st.set_page_config(
	page_title="기후 데이터 기반 북극 해빙 감소 예측 시스템",
	page_icon="🌍",
	layout="wide",
)


def app() -> None:
	st.title("기후 데이터 기반 북극 해빙 감소 예측 시스템")
	st.caption("과거 북극 해빙 면적 데이터를 바탕으로 향후 10년을 예측합니다.")

	st.sidebar.header("설정")
	model_name = st.sidebar.selectbox(
		"예측 모델 선택",
		["Linear Regression", "Random Forest", "Gradient Boosting"],
		index=0,
	)
	forecast_years = st.sidebar.slider("예측 연도 수", min_value=1, max_value=20, value=10)
	fill_method = st.sidebar.selectbox(
		"결측치 처리 방식",
		["interpolate", "ffill", "bfill"],
		index=0,
	)
	test_size = st.sidebar.slider("검증 데이터 비율", min_value=0.1, max_value=0.4, value=0.2)

	uploaded_file = st.file_uploader("CSV 파일 업로드", type=["csv"])

	if uploaded_file is not None:
		df_raw = load_csv_data(uploaded_file)
		st.success("업로드한 CSV를 불러왔습니다.")
	else:
		sample_path = Path("data") / "arctic_ice_extent_sample.csv"
		df_raw = load_csv_data(sample_path)
		st.info("업로드한 파일이 없어 샘플 데이터를 사용합니다.")

	st.subheader("1) 원본 데이터")
	st.dataframe(df_raw, use_container_width=True)

	columns = list(df_raw.columns)
	default_year_col = next((col for col in columns if "year" in col.lower()), columns[0])
	default_extent_col = next(
		(
			col
			for col in columns
			if any(key in col.lower() for key in ["extent", "ice", "area"])
		),
		columns[-1],
	)

	col1, col2 = st.columns(2)
	with col1:
		year_col = st.selectbox("연도 컬럼 선택", columns, index=columns.index(default_year_col))
	with col2:
		extent_col = st.selectbox(
			"해빙 면적 컬럼 선택",
			columns,
			index=columns.index(default_extent_col),
		)

	try:
		df_clean = preprocess_data(df_raw, year_col=year_col, extent_col=extent_col, fill_method=fill_method)
	except ValueError as exc:
		st.error(f"데이터 전처리 중 오류가 발생했습니다: {exc}")
		st.stop()

	st.subheader("2) 전처리 후 데이터")
	st.dataframe(df_clean, use_container_width=True)

	if len(df_clean) < 5:
		st.warning("데이터가 너무 적어 안정적인 예측이 어렵습니다. 최소 5개 이상 연도 데이터가 필요합니다.")
		st.stop()

	st.subheader("3) 연도별 북극 해빙 면적 변화")
	st.plotly_chart(plot_historical(df_clean), use_container_width=True)

	model = fit_model(df_clean, model_name=model_name)
	metrics = evaluate_model(df_clean, model_name=model_name, test_size=test_size)

	last_year = int(df_clean["year"].max())
	future_df = forecast_next_years(model, start_year=last_year + 1, years=forecast_years)

	st.subheader("4) 향후 예측 결과")
	st.plotly_chart(plot_forecast(df_clean, future_df), use_container_width=True)

	st.subheader("5) 예측 표")
	st.dataframe(future_df, use_container_width=True)

	current_extent = float(df_clean.loc[df_clean["year"] == last_year, "extent"].iloc[0])
	future_extent = float(future_df.iloc[-1]["predicted_extent"])
	decrease_rate = ((current_extent - future_extent) / current_extent) * 100 if current_extent != 0 else 0

	metric_col1, metric_col2, metric_col3 = st.columns(3)
	metric_col1.metric("현재 해빙 면적", f"{current_extent:.2f} 백만 km²")
	metric_col2.metric(f"{forecast_years}년 후 예측 면적", f"{future_extent:.2f} 백만 km²")
	metric_col3.metric("현재 대비 감소율", f"{decrease_rate:.2f}%")

	st.subheader("6) 모델 성능(검증용)")
	st.write(
		{
			"Model": model_name,
			"R2": round(metrics["r2"], 4),
			"MAE": round(metrics["mae"], 4),
			"RMSE": round(metrics["rmse"], 4),
		}
	)

	with st.expander("초보자를 위한 코드 설명"):
		st.markdown(
			"""
			- CSV 파일을 읽고, 연도와 해빙 면적 컬럼을 선택합니다.
			- 결측치는 보간(interpolate) 또는 앞/뒤 값으로 채웁니다.
			- 과거 데이터로 회귀 모델을 학습합니다.
			- 마지막 연도 다음부터 원하는 년 수만큼 예측합니다.
			- 현재 값과 미래 예측 값을 비교해 감소율을 계산합니다.
			"""
		)


if __name__ == "__main__":
	app()

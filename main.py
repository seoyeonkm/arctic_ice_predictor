from pathlib import Path

import pandas as pd
import streamlit as st

from src.data_utils import load_csv_data, preprocess_data
from src.model_utils import forecast_next_years, get_feature_importance, train_evaluate_time_split
from src.visualization import (
	plot_feature_importance,
	plot_forecast,
	plot_historical,
	plot_test_prediction,
)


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
		["Random Forest", "XGBoost"],
		index=1,
	)
	forecast_years = st.sidebar.slider("예측 연도 수", min_value=1, max_value=20, value=10)
	fill_method = st.sidebar.selectbox(
		"결측치 처리 방식",
		["interpolate", "ffill", "bfill"],
		index=0,
	)
	test_size = st.sidebar.slider("검증 데이터 비율", min_value=0.1, max_value=0.4, value=0.2)
	n_lags = st.sidebar.slider("시계열 lag 피처 수", min_value=2, max_value=5, value=3)

	data_source = st.sidebar.radio("데이터 소스", ["CSV 업로드", "NSIDC CSV URL", "샘플 데이터"], index=0)
	nsidc_url = st.sidebar.text_input(
		"NSIDC CSV URL",
		value="",
		help="NSIDC에서 제공하는 CSV 직접 링크를 넣으면 바로 불러옵니다.",
	)

	uploaded_file = st.file_uploader("CSV 파일 업로드", type=["csv"])

	if data_source == "CSV 업로드" and uploaded_file is not None:
		df_raw = load_csv_data(uploaded_file)
		st.success("업로드한 CSV를 불러왔습니다.")
	elif data_source == "NSIDC CSV URL" and nsidc_url.strip():
		try:
			df_raw = load_csv_data(nsidc_url.strip())
			st.success("NSIDC URL의 CSV를 불러왔습니다.")
		except Exception as exc:
			st.error(f"NSIDC CSV 불러오기에 실패했습니다: {exc}")
			st.stop()
	else:
		sample_path = Path("data") / "arctic_ice_extent_sample.csv"
		df_raw = load_csv_data(sample_path)
		st.info("입력 데이터가 없어 샘플 데이터를 사용합니다.")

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

	try:
		result = train_evaluate_time_split(
			df_clean,
			model_name=model_name,
			test_size=test_size,
			n_lags=n_lags,
		)
	except Exception as exc:
		st.error(f"모델 학습/평가 중 오류가 발생했습니다: {exc}")
		st.stop()

	model = result["model"]
	metrics = result["metrics"]
	feature_cols = result["feature_cols"]
	test_result = result["test_result"]
	history_df = result["history_df"]

	st.subheader("4) 시간 순서 검증 결과")
	st.plotly_chart(plot_test_prediction(test_result), use_container_width=True)

	future_df = forecast_next_years(
		model,
		history_df=history_df,
		feature_cols=feature_cols,
		years=forecast_years,
		n_lags=n_lags,
	)
	last_year = int(history_df["year"].max())

	st.subheader("5) 향후 예측 결과")
	st.plotly_chart(plot_forecast(df_clean, future_df), use_container_width=True)

	st.subheader("6) 예측 표")
	st.dataframe(future_df, use_container_width=True)

	current_extent = float(df_clean.loc[df_clean["year"] == last_year, "extent"].iloc[0])
	future_extent = float(future_df.iloc[-1]["predicted_extent"])
	decrease_rate = ((current_extent - future_extent) / current_extent) * 100 if current_extent != 0 else 0

	metric_col1, metric_col2, metric_col3 = st.columns(3)
	metric_col1.metric("현재 해빙 면적", f"{current_extent:.2f} 백만 km²")
	metric_col2.metric(f"{forecast_years}년 후 예측 면적", f"{future_extent:.2f} 백만 km²")
	metric_col3.metric("현재 대비 감소율", f"{decrease_rate:.2f}%")

	st.subheader("7) 모델 성능(시간 순서 검증)")
	st.write(
		{
			"Model": model_name,
			"R2": round(metrics["r2"], 4),
			"MAE": round(metrics["mae"], 4),
			"RMSE": round(metrics["rmse"], 4),
		}
	)

	importance_df = get_feature_importance(model, feature_cols=feature_cols)
	if not importance_df.empty:
		st.subheader("8) Feature Importance")
		st.plotly_chart(plot_feature_importance(importance_df), use_container_width=True)
		st.dataframe(importance_df, use_container_width=True)

		top_feature = importance_df.iloc[0]["feature"]
		top_importance = float(importance_df.iloc[0]["importance"])
		st.info(
			f"가장 영향력이 큰 변수는 '{top_feature}'이며 중요도는 {top_importance:.4f} 입니다. "
			"이 값을 중심으로 예측 해석을 진행할 수 있습니다."
		)

	with st.expander("초보자를 위한 코드 설명"):
		st.markdown(
			"""
			- NSIDC CSV URL 또는 업로드 CSV에서 데이터를 불러옵니다.
			- 시계열 순서를 유지한 분할(앞: 학습, 뒤: 검증)로 모델 성능을 확인합니다.
			- 모델은 Random Forest 또는 XGBoost를 사용합니다.
			- lag/이동평균 피처를 만들어 미래를 재귀적으로 예측합니다.
			- Feature Importance로 어떤 변수가 예측에 크게 기여했는지 해석합니다.
			"""
		)


if __name__ == "__main__":
	app()

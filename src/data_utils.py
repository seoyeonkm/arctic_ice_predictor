import pandas as pd


def load_csv_data(filepath):
    """CSV 파일을 DataFrame으로 읽어온다."""
    return pd.read_csv(filepath)


def preprocess_data(df, year_col, extent_col, fill_method="interpolate"):
    """
    연도/해빙면적 컬럼을 year, extent로 통일하고
    숫자 변환, 정렬, 결측치 처리를 수행한다.
    """
    if year_col not in df.columns or extent_col not in df.columns:
        raise ValueError("선택한 컬럼이 데이터에 없습니다.")

    data = df[[year_col, extent_col]].copy()
    data.columns = ["year", "extent"]

    data["year"] = pd.to_numeric(data["year"], errors="coerce")
    data["extent"] = pd.to_numeric(data["extent"], errors="coerce")

    data = data.dropna(subset=["year"])
    data["year"] = data["year"].astype(int)
    data = data.sort_values("year").drop_duplicates(subset=["year"])

    if fill_method == "interpolate":
        data["extent"] = data["extent"].interpolate(method="linear")
    elif fill_method == "ffill":
        data["extent"] = data["extent"].ffill()
    elif fill_method == "bfill":
        data["extent"] = data["extent"].bfill()
    else:
        raise ValueError("지원하지 않는 결측치 처리 방식입니다.")

    data = data.dropna(subset=["extent"])

    if data.empty:
        raise ValueError("전처리 후 사용 가능한 데이터가 없습니다.")

    return data.reset_index(drop=True)

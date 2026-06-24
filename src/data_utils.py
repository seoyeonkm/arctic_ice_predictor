from pathlib import Path
from typing import Union

import pandas as pd


def load_csv_data(source: Union[str, Path, object]) -> pd.DataFrame:
    """CSV 파일을 DataFrame으로 읽어온다."""
    return pd.read_csv(source)


def preprocess_data(
    df: pd.DataFrame,
    year_col: str,
    extent_col: str,
    fill_method: str = "interpolate",
) -> pd.DataFrame:
    """
    연도/해빙면적 컬럼을 표준 컬럼명(year, extent)으로 변환하고 결측치를 처리한다.
    """
    if year_col not in df.columns or extent_col not in df.columns:
        raise ValueError("선택한 컬럼이 데이터에 없습니다.")

    out = df[[year_col, extent_col]].copy()
    out.columns = ["year", "extent"]

    out["year"] = pd.to_numeric(out["year"], errors="coerce")
    out["extent"] = pd.to_numeric(out["extent"], errors="coerce")
    out = out.dropna(subset=["year"])
    out["year"] = out["year"].astype(int)
    out = out.sort_values("year").drop_duplicates(subset=["year"], keep="last")

    if fill_method == "interpolate":
        out["extent"] = out["extent"].interpolate(method="linear")
    elif fill_method == "ffill":
        out["extent"] = out["extent"].ffill()
    elif fill_method == "bfill":
        out["extent"] = out["extent"].bfill()
    else:
        raise ValueError("지원하지 않는 결측치 처리 방식입니다.")

    out = out.dropna(subset=["extent"])

    if out.empty:
        raise ValueError("전처리 후 사용 가능한 데이터가 없습니다.")

    return out.reset_index(drop=True)

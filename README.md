# 기후 데이터 기반 북극 해빙 감소 예측 시스템

Python + Streamlit 기반으로, 과거 북극 해빙 면적 데이터를 분석하고 향후 10년을 예측하는 프로젝트입니다.

## 1. 프로젝트 구조

```text
artic_ice_predictor/
├─ main.py
├─ requirements.txt
├─ data/
│  └─ arctic_ice_extent_sample.csv
└─ src/
   ├─ data_utils.py
   ├─ model_utils.py
   └─ visualization.py
```

## 2. 기능 요약

1. CSV 파일 불러오기(업로드 / NSIDC URL / 샘플 데이터)
2. 데이터 전처리 및 결측치 처리
3. 연도별 북극 해빙 면적 변화 시각화
4. Random Forest / XGBoost 모델 학습
5. 시간 순서(시계열) 분할 기반 검증
6. 향후 10년(기본값) 재귀 예측
7. 예측 결과를 그래프와 표로 출력
8. 현재 대비 감소율 계산
9. Feature Importance 분석 및 해석
10. Streamlit 대시보드 제공
11. 함수 단위 코드 분리
12. 초보자용 설명 포함

## 3. CSV 데이터 형식

최소 2개 컬럼이 필요합니다.

- 연도 컬럼 예: `year`
- 해빙 면적 컬럼 예: `extent_million_km2`

앱에서 컬럼을 직접 선택할 수 있어, 컬럼명이 조금 달라도 사용할 수 있습니다.

## 4. 실행 방법

### 4-1. 가상환경 생성(권장)

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 4-2. 패키지 설치

```powershell
pip install -r requirements.txt
```

### 4-3. 앱 실행

```powershell
streamlit run main.py
```

브라우저가 열리면 대시보드에서 CSV를 업로드하고 분석/예측 결과를 확인할 수 있습니다.

## 5. 초보자 참고

- `src/data_utils.py`: 데이터 읽기 + 결측치 처리
- `src/model_utils.py`: 모델 학습/평가/미래 예측
- `src/visualization.py`: 그래프 그리기
- `main.py`: Streamlit 화면과 전체 흐름 제어

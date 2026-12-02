# 🏠 서울 아파트 매매가 예측 서비스 (내 집 마련 계산기)

서울시 아파트 **실거래 데이터(2025년)**로 학습한 머신러닝 **회귀 모델**을 이용해,
아파트의 예상 매매가를 예측하고 내 집 마련에 필요한 정보를 계산해 주는 **CLI 프로그램**입니다.

> 데이터과학과 인공지능 과제 — 데이터 기반 예측 모델 및 서비스 개발하기

## 주요 기능

| 메뉴 | 기능 | 설명 |
|---|---|---|
| 1 | **예상 매매가 계산** | 자치구·법정동·전용면적·층·건축년도를 입력하면 예상 매매가, ㎡당·평당 가격, 오차 범위를 알려줌 |
| 2 | **자금 계획 계산** | 예상 매매가를 바탕으로 LTV·금리·대출 기간·월 소득을 입력하면 대출금, 필요한 자기자본, 월 상환액(원리금균등), 총 이자, 소득 대비 상환 비율을 계산 |
| 3 | **매물 가격 적정성 판단** | 매물 호가를 입력하면 예측가와 비교해 고평가 / 적정 / 저평가를 판정하고, 자치구 평균 ㎡당 가격과 비교 |

## 실행 방법

```bash
# 1. 필요한 패키지 설치
pip install -r requirements.txt

# 2. 응용 SW 실행 (학습된 모델 models/apt_price_model.joblib 포함)
python app.py

# (선택) 모델을 처음부터 다시 학습하려면 — 수 분 소요
python train_model.py
```

## 프로젝트 구조

```
ds_ai_assignment/
├── train_model.py          # 모델 생성 코드: 전처리·탐색적 분석·알고리즘 비교·튜닝·평가·저장
├── app.py                  # 응용 SW: 저장된 모델을 joblib으로 불러와 3가지 기능 제공
├── data/seoul_real_estate_2025.csv   # 원본 데이터 (cp949)
├── models/                 # apt_price_model.joblib(모델), apt_price_meta.joblib(앱용 정보)
├── figures/                # 탐색적 분석·평가 그래프
├── results/model_results.txt   # 학습·평가 결과 기록
└── docs/copilot_prompts.md # GitHub Copilot에 요청한 프롬프트 기록
```

## 데이터

- 출처: [서울 열린데이터광장 – 서울시 부동산 실거래가 정보(OA-21275)](https://data.seoul.go.kr/dataList/OA-21275/S/1/datasetView.do)
- 수집: 접수연도 2025 필터 후 CSV 내려받기 (135,053건, 21개 열), 이용허락범위 제한 없음
- 정제 후 사용: 아파트 매매 74,893건 (취소 거래, 건축년도 0, 지하층, 중복 제거)

## 모델

- 입력 피쳐: 자치구명, 법정동명(원-핫 인코딩) / 건물면적(㎡), 층, 건축년도(표준화)
- 레이블: 물건금액(만원) → **회귀 문제**
- 이상치: IsolationForest를 학습 데이터의 피쳐에만 적용 (600건 제거)
- 알고리즘 비교 (5-fold 교차검증 R²)

| 모델 | 평균 R² |
|---|---|
| **RandomForestRegressor** | **0.941** |
| GradientBoostingRegressor | 0.814 |
| DecisionTreeRegressor | 0.796 |
| LinearRegression | 0.788 |
| Ridge | 0.788 |

- 튜닝: GridSearchCV → n_estimators=200, max_depth=20, min_samples_leaf=2
- **최종 평가(평가 데이터 20%)**: **R² = 0.9155** (기준 R² ≥ 0.80 통과), MAE 15,316만원, RMSE 26,592만원

> 회귀 문제이므로 과제의 "정확도 80%" 기준은 분류 지표인 정확도 대신 회귀 성능 지표인 **결정계수 R² ≥ 0.80**으로 평가했습니다.

## 개발 환경

- Python, VS Code, **GitHub Copilot**(자연어 요청으로 코드 생성 → 실행·검증·수정), scikit-learn 1.9.0

## 참고 자료

- 강의 예제 코드: https://github.com/cgsong0730/ds_and_ai (assignment/ex_auto_logistic_model.py, ex_auto_logistic_app.py의 모델/앱 분리 구조와 joblib 저장 방식 참고)
- scikit-learn User Guide: https://scikit-learn.org/stable/user_guide.html

# GitHub Copilot 사용 기록 (프롬프트)

## 프롬프트 1 — 모델 생성 코드 (train_model.py)

서울 아파트 매매가를 예측하는 회귀 모델을 만드는 train_model.py 파일을 프로젝트 최상위 폴더에 작성하고 실행해줘. 데이터는 data/seoul_real_estate_2025.csv (서울 열린데이터광장 '서울시 부동산 실거래가 정보' 2025년분, 인코딩 cp949)야. 요구사항:

1. 데이터 불러오기: pd.read_csv(..., encoding="cp949"). df.shape, df.info(), df.isnull().sum() 출력.
2. 전처리(정제):
   - 건물용도가 "아파트"인 행만 사용
   - 취소일 값이 있는 행(취소된 거래)은 제외
   - 건축년도가 0인 값은 결측치(NaN)로 바꾼 뒤 해당 행 삭제
   - 층이 1 미만인 행 제외, 중복 행 제거
   - 사용할 열: 입력 피쳐 = 자치구명, 법정동명(범주형), 건물면적(㎡), 층, 건축년도(숫자형) / 레이블 = 물건금액(만원)
3. 탐색적 분석: describe() 출력, 숫자형 열 상관계수 히트맵(seaborn heatmap), 매매가 히스토그램, 자치구별 평균 매매가 막대그래프를 figures 폴더에 png로 저장 (한글 폰트: macOS는 AppleGothic, 마이너스 깨짐 방지 설정 포함).
4. train_test_split으로 학습 80% / 평가 20% 분할 (random_state=42).
5. 이상치 처리: IsolationForest(contamination=0.01, random_state=42)를 학습 데이터의 숫자형 피쳐와 레이블에만 fit해서 이상(-1)으로 판정된 학습 데이터 행을 제거 (평가 데이터에는 적용하지 않아 데이터 누수 방지). 제거 개수 출력.
6. 전처리 파이프라인: ColumnTransformer로 범주형은 OneHotEncoder(handle_unknown="ignore"), 숫자형은 StandardScaler 적용. make_pipeline으로 전처리와 모델을 하나로 묶기.
7. 알고리즘 비교: LinearRegression, Ridge(alpha=1.0), DecisionTreeRegressor(max_depth=10), RandomForestRegressor(n_estimators=100), GradientBoostingRegressor 5개를 학습 데이터에서 cross_val_score(cv=5, scoring="r2")로 비교하고 평균 R²를 표로 출력. (random_state=42, 가능한 모델은 n_jobs=-1)
8. 하이퍼파라미터 튜닝: 교차검증 점수가 가장 높은 RandomForestRegressor에 대해 GridSearchCV(cv=3, scoring="r2", n_jobs=-1)로 n_estimators [100, 200], max_depth [None, 20], min_samples_leaf [1, 2] 조합 탐색. best_params_, best_score_ 출력.
9. 최종 평가: 최적 모델로 평가 데이터의 R², MAE, RMSE 출력. "정확도 기준(R² ≥ 0.80) 통과 여부"도 출력. 실제값 vs 예측값 산점도를 figures에 저장.
10. 저장: joblib.dump로 최적 모델을 models/apt_price_model.joblib에 저장. 그리고 앱에서 입력값 검증과 비교에 쓸 정보(자치구별 법정동 목록, 면적·층·건축년도의 최솟값/최댓값, 자치구별 ㎡당 평균 매매가, 평가 데이터 MAE)를 딕셔너리로 만들어 models/apt_price_meta.joblib에 저장. models 폴더가 없으면 생성.
11. 각 단계마다 한국어 주석을 달고, 경로는 pathlib의 Path(__file__) 기준으로 지정해줘.

## 프롬프트 2 — 모델 파일 크기 축소 및 결과 기록 (train_model.py 수정)

train_model.py를 다음과 같이 수정하고 다시 실행해줘.
1. 저장된 모델 파일(models/apt_price_model.joblib)이 약 857MB로 너무 커서 앱 실행이 느려. GridSearchCV 탐색 범위를 n_estimators [100, 200], max_depth [15, 20], min_samples_leaf [2, 4]로 바꿔서 과대적합과 모델 크기를 함께 줄이고, joblib.dump에 compress=3 옵션을 추가해줘. 저장 후 모델 파일 크기(MB)를 출력해줘.
2. 실행 결과를 보고서에 쓸 수 있도록 results/model_results.txt 파일에 저장해줘: 원본/정제 후 데이터 크기, IsolationForest 제거 개수, 알고리즘별 5-fold 교차검증 R² 평균·표준편차 표, GridSearchCV 최적 파라미터와 점수, 평가 데이터 R²·MAE·RMSE, R² ≥ 0.80 통과 여부, 모델 파일 크기. (콘솔 출력도 그대로 유지)
3. 나머지 코드는 바꾸지 마.

## 프롬프트 3 — 이상치 처리 기준 수정 (train_model.py 수정)

train_model.py에서 교차검증 R²(약 0.92~0.94)보다 평가 데이터 R²(0.858)가 크게 낮게 나왔어. 원인을 확인해 보니 IsolationForest에 레이블(물건금액)까지 넣어서, 실제로 존재하는 고가 아파트 거래(제거된 행의 평균 약 57억 원)를 이상치로 지워버렸기 때문이야. 다음과 같이 수정하고 다시 실행해줘.
1. IsolationForest는 레이블(물건금액)을 빼고 숫자형 피쳐(건물면적(㎡), 층, 건축년도)만으로 fit_predict 하도록 바꿔줘. 학습 데이터에만 적용하는 것은 그대로 유지.
2. 제거된 행과 남은 행의 평균 매매가를 각각 출력하고 results/model_results.txt에도 기록해줘.
3. 주석에 "레이블을 넣으면 실제 고가 거래가 이상치로 제거되어 평가 성능이 떨어지므로 피쳐만 사용"이라는 이유를 적어줘.
4. 나머지 코드는 바꾸지 마.

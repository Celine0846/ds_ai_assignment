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

## 프롬프트 4 — 응용 SW 기능 A: 예상 매매가 계산 (app.py)

모델을 활용하는 응용 SW인 app.py를 프로젝트 최상위 폴더에 새로 만들어줘. 터미널에서 실행하는 CLI 프로그램이고, 이번에는 기능 A만 구현해(기능 B, C는 나중에 추가할 거라 메뉴에 넣지 마).
1. 시작 시 joblib.load로 models/apt_price_model.joblib(모델)와 models/apt_price_meta.joblib(메타데이터: district_dongs, feature_ranges, district_avg_price_per_sqm, evaluation_mae)를 불러와. 파일이 없으면 "먼저 train_model.py를 실행하세요" 안내 후 종료. 경로는 Path(__file__) 기준.
2. 메인 메뉴를 반복해서 보여줘: "1. 예상 매매가 계산", "0. 종료". 잘못된 입력이면 다시 입력받기.
3. 기능 A(예상 매매가 계산): 사용자에게 다음을 입력받아.
   - 자치구: 메타데이터의 자치구 목록을 번호와 함께 보여주고 번호로 선택
   - 법정동: 선택한 자치구의 법정동 목록을 번호와 함께 보여주고 번호로 선택
   - 전용면적(㎡), 층, 건축년도: feature_ranges의 최솟값~최댓값 범위 안의 숫자만 허용 (층과 건축년도는 정수)
   입력값으로 DataFrame을 만들어(열 이름: 자치구명, 법정동명, 건물면적(㎡), 층, 건축년도) model.predict로 예상 매매가(만원)를 계산하고 출력해:
   - 예상 매매가를 "X억 Y만원" 형식과 만원 단위로 함께 표시
   - ㎡당 가격과 평당 가격(1평 = 3.3058㎡)
   - 오차 범위 참고: 예상가 ± 평가 데이터 MAE (하한은 0 이상)
   - "2025년 서울시 실거래 데이터 기반 예측이며 실제 시세와 다를 수 있음" 안내
4. 숫자 입력 검증은 함수(read_number 등)로 분리하고, Ctrl+C나 입력 종료(EOFError) 시 "입력이 취소되었습니다." 출력 후 정상 종료.
5. 함수 단위로 나누고 한국어 주석을 달아줘. 나중에 기능 B(자금 계획 계산), C(매물 가격 적정성 판단)를 추가할 때 기능 A의 입력·예측 함수를 재사용할 수 있게 "아파트 정보 입력 함수"와 "매매가 예측 함수"를 분리해줘.
6. 다 만들면 python app.py로 실행해서 1번 기능을 한 번 시험해보고 종료해줘.

## 프롬프트 5 — GitHub 공개 레포지토리 생성 및 push

이 폴더는 이미 git 저장소이고 커밋이 3개 있어(데이터 수집, 모델 생성, 기능 A). 내 GitHub 계정(Celine0846)에 ds_ai_assignment라는 이름의 **Public(공개)** 레포지토리를 만들고, 원격 저장소 origin으로 연결한 다음 main 브랜치를 push해줘. gh CLI가 있으면 gh repo create를 쓰고, 없으면 VS Code의 GitHub 기능을 써줘. 기존 커밋 내용과 메시지는 절대 바꾸지 말고, 끝나면 레포지토리 주소와 git log --oneline 결과를 보여줘.

## 프롬프트 6 — 응용 SW 기능 B: 자금 계획 계산 (app.py 수정)

app.py에 기능 B "자금 계획 계산"을 추가해줘. 기능 A 코드는 바꾸지 말고, 기능 A의 collect_apartment_info와 predict_price 함수를 재사용해.
1. 메인 메뉴에 "2. 자금 계획 계산"을 추가 (메뉴: 1. 예상 매매가 계산 / 2. 자금 계획 계산 / 0. 종료). 잘못된 입력 안내 문구도 0~2에 맞게 수정.
2. 기능 B 흐름:
   - 아파트 정보를 입력받아 예상 매매가(만원)를 예측하고 먼저 보여줌
   - 추가 입력(read_number로 범위 검증): 대출 비율 LTV(%) 0~80, 연 금리(%) 0~20, 대출 기간(년) 1~50 정수, 월 소득(만원) 1~100000
   - 계산: 대출금 = 예상 매매가 × LTV / 100, 필요한 자기자본 = 예상 매매가 − 대출금
     월 상환액은 원리금균등상환 공식 대출금 × r × (1+r)^n / ((1+r)^n − 1) 사용 (r = 연 금리/12/100, n = 대출 기간×12). 금리가 0이면 대출금 / n. 대출금이 0이면 월 상환액 0.
     총 상환액 = 월 상환액 × n, 총 이자 = 총 상환액 − 대출금
     월 소득 대비 상환 비율(%) = 월 상환액 / 월 소득 × 100
   - 출력: 예상 매매가, 대출금, 필요한 자기자본(모두 "X억 Y만원" 형식), 월 상환액(만원), 총 이자, 소득 대비 상환 비율.
     상환 비율이 40% 초과면 "소득 대비 상환 부담이 큽니다(참고: 은행권 DSR 규제 기준 40%)", 이하면 "상환 부담이 감당 가능한 수준입니다" 안내.
   - "실제 대출 한도·금리는 금융기관 심사와 규제에 따라 다를 수 있음" 안내
3. 계산 로직은 calculate_loan_plan 같은 별도 함수로 분리하고(입력·출력과 분리), 한국어 주석을 달아줘.
4. 다 만들면 python app.py로 2번 기능을 한 번 시험해보고 종료해줘.

## 프롬프트 7 — 응용 SW 기능 C: 매물 가격 적정성 판단 (app.py 수정)

app.py에 기능 C "매물 가격 적정성 판단"을 추가해줘. 기능 A, B 코드는 바꾸지 말고 collect_apartment_info, predict_price, read_number, format_price를 재사용해.
1. 메인 메뉴에 "3. 매물 가격 적정성 판단" 추가 (메뉴: 1 / 2 / 3 / 0. 종료). 잘못된 입력 안내 문구도 0~3에 맞게 수정.
2. 기능 C 흐름:
   - 아파트 정보를 입력받고, 부동산에 나온 매물 호가(만원)를 read_number로 입력받음 (범위 1~5000000)
   - 모델로 예상 매매가를 예측하고, 차이 = 호가 − 예상 매매가, 차이율(%) = 차이 / 예상 매매가 × 100 계산
   - 판정 기준은 메타데이터의 평가 데이터 MAE(evaluation_mae) 사용: 차이가 +MAE 초과면 "고평가(비싸게 나온 매물)", −MAE 미만이면 "저평가(싸게 나온 매물)", 그 사이면 "적정 가격"
   - 추가 비교: 호가의 ㎡당 가격과 해당 자치구 ㎡당 평균 매매가(district_avg_price_per_sqm)를 비교해 자치구 평균보다 몇 % 높은지/낮은지 출력
   - 출력: 호가와 예상 매매가("X억 Y만원"), 차이 금액과 차이율, 판정 결과, 판정 기준(±MAE 금액), 자치구 평균 대비 ㎡당 가격 비교, "모델 예측 기반 참고용이며 실제 거래 시 현장 확인 필요" 안내
3. 판정 로직은 judge_listing_price 같은 별도 함수로 분리하고 한국어 주석을 달아줘.
4. 다 만들면 python app.py로 3번 기능을 한 번 시험해보고 종료해줘. 커밋은 하지 마.

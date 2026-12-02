"""서울 아파트 매매가 회귀 모델 학습 및 저장 스크립트."""

from pathlib import Path
import sys

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


def main() -> None:
    # 프로젝트 경로와 결과 폴더를 스크립트 위치를 기준으로 설정합니다.
    project_dir = Path(__file__).resolve().parent
    data_path = project_dir / "data" / "seoul_real_estate_2025.csv"
    figures_dir = project_dir / "figures"
    models_dir = project_dir / "models"
    results_dir = project_dir / "results"
    figures_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # 원본 데이터를 CP949 인코딩으로 불러오고 기본 현황을 확인합니다.
    df = pd.read_csv(data_path, encoding="cp949")
    print("원본 데이터 크기:", df.shape)
    print("\n원본 데이터 정보:")
    df.info()
    print("\n원본 결측치 개수:")
    print(df.isnull().sum())

    # 분석에 필요한 숫자형 항목을 정리하고 조건에 맞지 않는 거래를 제거합니다.
    categorical_features = ["자치구명", "법정동명"]
    numeric_features = ["건물면적(㎡)", "층", "건축년도"]
    target = "물건금액(만원)"
    required_columns = categorical_features + numeric_features + [target]

    clean_df = df.loc[df["건물용도"].eq("아파트")].copy()
    clean_df = clean_df.loc[clean_df["취소일"].isna()].copy()
    for column in numeric_features + [target]:
        clean_df[column] = pd.to_numeric(clean_df[column], errors="coerce")
    clean_df["건축년도"] = clean_df["건축년도"].replace(0, np.nan)
    clean_df = clean_df.dropna(subset=required_columns)
    clean_df = clean_df.loc[clean_df["층"] >= 1].drop_duplicates().copy()
    print("\n정제 후 데이터 크기:", clean_df.shape)
    print("\n정제 데이터 기술 통계:")
    print(clean_df[required_columns].describe())

    # 숫자형 변수 간 상관관계, 매매가 분포, 자치구별 평균 매매가를 시각화합니다.
    if sys.platform == "darwin":
        plt.rcParams["font.family"] = "AppleGothic"
    plt.rcParams["axes.unicode_minus"] = False

    numeric_df = clean_df[numeric_features + [target]]
    plt.figure(figsize=(9, 7))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("숫자형 변수 상관관계")
    plt.tight_layout()
    plt.savefig(figures_dir / "correlation_heatmap.png", dpi=150)
    plt.close()

    plt.figure(figsize=(9, 6))
    sns.histplot(clean_df[target], bins=50, kde=True)
    plt.title("서울 아파트 매매가 분포")
    plt.xlabel("매매가 (만원)")
    plt.ylabel("거래 건수")
    plt.tight_layout()
    plt.savefig(figures_dir / "price_histogram.png", dpi=150)
    plt.close()

    district_avg_price = clean_df.groupby("자치구명", observed=True)[target].mean()
    district_avg_price = district_avg_price.sort_values(ascending=False)
    plt.figure(figsize=(13, 7))
    sns.barplot(x=district_avg_price.index, y=district_avg_price.values, color="steelblue")
    plt.title("자치구별 평균 아파트 매매가")
    plt.xlabel("자치구")
    plt.ylabel("평균 매매가 (만원)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(figures_dir / "district_avg_price.png", dpi=150)
    plt.close()

    # 동일한 무작위 시드로 학습용 데이터와 평가용 데이터를 분리합니다.
    X = clean_df[categorical_features + numeric_features]
    y = clean_df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 레이블을 넣으면 실제 고가 거래가 이상치로 제거되어 평가 성능이 떨어지므로 피쳐만 사용합니다.
    isolation_train = X_train[numeric_features].copy()
    isolation_forest = IsolationForest(contamination=0.01, random_state=42)
    inlier_mask = isolation_forest.fit_predict(isolation_train) == 1
    removed_outliers = int((~inlier_mask).sum())
    removed_mean_price = float(y_train.loc[~inlier_mask].mean())
    remaining_mean_price = float(y_train.loc[inlier_mask].mean())
    X_train = X_train.loc[inlier_mask].copy()
    y_train = y_train.loc[inlier_mask].copy()
    print(f"\nIsolationForest 학습 데이터 이상치 제거 개수: {removed_outliers}")
    print(f"제거된 행의 평균 매매가: {removed_mean_price:.2f} 만원")
    print(f"남은 행의 평균 매매가: {remaining_mean_price:.2f} 만원")

    # 범주형은 원-핫 인코딩하고 숫자형은 표준화하는 공통 전처리를 정의합니다.
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("numeric", StandardScaler(), numeric_features),
        ]
    )

    # 다섯 회귀 알고리즘의 5-fold 교차검증 R² 평균을 비교합니다.
    model_specs = [
        ("LinearRegression", LinearRegression()),
        ("Ridge", Ridge(alpha=1.0)),
        (
            "DecisionTreeRegressor",
            DecisionTreeRegressor(max_depth=10, random_state=42),
        ),
        (
            "RandomForestRegressor",
            RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        ),
        ("GradientBoostingRegressor", GradientBoostingRegressor(random_state=42)),
    ]
    comparison_results = []
    for model_name, estimator in model_specs:
        pipeline = make_pipeline(preprocessor, estimator)
        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=5,
            scoring="r2",
            n_jobs=-1,
        )
        comparison_results.append(
            {"모델": model_name, "평균 R²": scores.mean(), "표준편차": scores.std()}
        )
    comparison_table = pd.DataFrame(comparison_results).sort_values(
        "평균 R²", ascending=False
    )
    comparison_table_text = comparison_table.to_string(
        index=False, float_format=lambda value: f"{value:.4f}"
    )
    print("\n알고리즘별 5-fold 교차검증 결과:")
    print(comparison_table_text)

    # RandomForestRegressor의 지정된 파라미터 조합을 3-fold 교차검증으로 탐색합니다.
    forest_pipeline = make_pipeline(
        preprocessor,
        RandomForestRegressor(random_state=42, n_jobs=-1),
    )
    parameter_grid = {
        "randomforestregressor__n_estimators": [100, 200],
        "randomforestregressor__max_depth": [15, 20],
        "randomforestregressor__min_samples_leaf": [2, 4],
    }
    grid_search = GridSearchCV(
        forest_pipeline,
        param_grid=parameter_grid,
        cv=3,
        scoring="r2",
        n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_
    print("\nGridSearchCV 최적 파라미터:", grid_search.best_params_)
    print(f"GridSearchCV 최고 평균 R²: {grid_search.best_score_:.4f}")

    # 최적 모델을 학습과 무관하게 보류한 평가 데이터에서 측정하고 산점도를 저장합니다.
    y_pred = best_model.predict(X_test)
    test_r2 = r2_score(y_test, y_pred)
    test_mae = mean_absolute_error(y_test, y_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print("\n최종 평가 결과:")
    print(f"평가 데이터 R²: {test_r2:.4f}")
    print(f"평가 데이터 MAE: {test_mae:.2f} 만원")
    print(f"평가 데이터 RMSE: {test_rmse:.2f} 만원")
    print(f"정확도 기준(R² ≥ 0.80) 통과 여부: {'통과' if test_r2 >= 0.80 else '미통과'}")

    plt.figure(figsize=(8, 8))
    sns.scatterplot(x=y_test, y=y_pred, alpha=0.45, s=18)
    lower = min(float(y_test.min()), float(np.min(y_pred)))
    upper = max(float(y_test.max()), float(np.max(y_pred)))
    plt.plot([lower, upper], [lower, upper], "r--", label="이상적인 예측")
    plt.title("실제 매매가와 예측 매매가")
    plt.xlabel("실제 매매가 (만원)")
    plt.ylabel("예측 매매가 (만원)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "actual_vs_predicted.png", dpi=150)
    plt.close()

    # 최적 파이프라인과 앱에서 사용할 지역·입력 범위·평가 정보를 저장합니다.
    model_path = models_dir / "apt_price_model.joblib"
    metadata_path = models_dir / "apt_price_meta.joblib"
    joblib.dump(best_model, model_path, compress=3)
    model_size_mb = model_path.stat().st_size / (1024 * 1024)
    print(f"모델 파일 크기: {model_size_mb:.2f} MB")

    district_dongs = (
        clean_df.groupby("자치구명", observed=True)["법정동명"]
        .apply(lambda values: sorted(values.dropna().unique().tolist()))
        .to_dict()
    )
    feature_ranges = {
        column: {
            "min": float(clean_df[column].min()),
            "max": float(clean_df[column].max()),
        }
        for column in numeric_features
    }
    district_avg_price_per_sqm = (
        clean_df.assign(_price_per_sqm=clean_df[target] / clean_df["건물면적(㎡)"])
        .groupby("자치구명", observed=True)["_price_per_sqm"]
        .mean()
        .to_dict()
    )
    metadata = {
        "district_dongs": district_dongs,
        "feature_ranges": feature_ranges,
        "district_avg_price_per_sqm": {
            district: float(price)
            for district, price in district_avg_price_per_sqm.items()
        },
        "evaluation_mae": float(test_mae),
    }
    joblib.dump(metadata, metadata_path)
    print(f"\n모델 저장 경로: {model_path}")
    print(f"앱 메타데이터 저장 경로: {metadata_path}")
    print(f"그래프 저장 경로: {figures_dir}")

    report_path = results_dir / "model_results.txt"
    report = "\n".join(
        [
            "서울 아파트 매매가 모델 학습 결과",
            "",
            f"원본 데이터 크기: {df.shape}",
            f"정제 후 데이터 크기: {clean_df.shape}",
            f"IsolationForest 학습 데이터 이상치 제거 개수: {removed_outliers}",
            f"제거된 행의 평균 매매가: {removed_mean_price:.2f} 만원",
            f"남은 행의 평균 매매가: {remaining_mean_price:.2f} 만원",
            "",
            "알고리즘별 5-fold 교차검증 결과 (R² 평균 및 표준편차):",
            comparison_table_text,
            "",
            f"GridSearchCV 최적 파라미터: {grid_search.best_params_}",
            f"GridSearchCV 최고 평균 R²: {grid_search.best_score_:.4f}",
            "",
            f"평가 데이터 R²: {test_r2:.4f}",
            f"평가 데이터 MAE: {test_mae:.2f} 만원",
            f"평가 데이터 RMSE: {test_rmse:.2f} 만원",
            f"정확도 기준(R² ≥ 0.80) 통과 여부: {'통과' if test_r2 >= 0.80 else '미통과'}",
            f"모델 파일 크기: {model_size_mb:.2f} MB",
        ]
    )
    report_path.write_text(report + "\n", encoding="utf-8")
    print(f"학습 결과 보고서 저장 경로: {report_path}")


if __name__ == "__main__":
    main()

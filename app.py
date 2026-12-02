"""서울 아파트 예상 매매가를 계산하는 CLI 프로그램."""

from pathlib import Path
from typing import Any

import joblib
import pandas as pd


def load_model_and_metadata() -> tuple[Any | None, dict[str, Any] | None]:
    """프로젝트 models 폴더에서 학습된 모델과 메타데이터를 불러옵니다."""
    project_dir = Path(__file__).resolve().parent
    model_path = project_dir / "models" / "apt_price_model.joblib"
    metadata_path = project_dir / "models" / "apt_price_meta.joblib"

    try:
        model = joblib.load(model_path)
        metadata = joblib.load(metadata_path)
    except FileNotFoundError:
        print("모델 파일 또는 메타데이터 파일이 없습니다. 먼저 train_model.py를 실행하세요.")
        return None, None

    return model, metadata


def read_number(
    prompt: str,
    minimum: float,
    maximum: float,
    *,
    integer: bool = False,
) -> float | int:
    """범위와 정수 여부를 확인하며 숫자를 입력받습니다."""
    while True:
        value_text = input(prompt).strip()
        try:
            value = float(value_text)
        except ValueError:
            print("숫자로 입력해 주세요.")
            continue

        if not minimum <= value <= maximum:
            print(f"{minimum:g} 이상 {maximum:g} 이하로 입력해 주세요.")
            continue
        if integer and not value.is_integer():
            print("정수로 입력해 주세요.")
            continue

        return int(value) if integer else value


def select_from_list(title: str, items: list[str]) -> str:
    """목록을 번호와 함께 보여주고 하나를 선택받습니다."""
    print(f"\n{title}:")
    for index, item in enumerate(items, start=1):
        print(f"{index}. {item}")

    selected_index = read_number("번호를 선택하세요: ", 1, len(items), integer=True)
    return items[selected_index - 1]


def collect_apartment_info(metadata: dict[str, Any]) -> pd.DataFrame:
    """자치구, 법정동, 면적, 층, 건축년도를 입력받아 모델 입력을 만듭니다."""
    district = select_from_list("자치구", sorted(metadata["district_dongs"]))
    dong = select_from_list(
        "법정동", sorted(metadata["district_dongs"][district])
    )
    feature_ranges = metadata["feature_ranges"]

    area = read_number(
        f"전용면적(㎡) ({feature_ranges['건물면적(㎡)']['min']:g}~"
        f"{feature_ranges['건물면적(㎡)']['max']:g}): ",
        feature_ranges["건물면적(㎡)"]["min"],
        feature_ranges["건물면적(㎡)"]["max"],
    )
    floor = read_number(
        f"층 ({feature_ranges['층']['min']:g}~{feature_ranges['층']['max']:g}): ",
        feature_ranges["층"]["min"],
        feature_ranges["층"]["max"],
        integer=True,
    )
    built_year = read_number(
        f"건축년도 ({feature_ranges['건축년도']['min']:g}~"
        f"{feature_ranges['건축년도']['max']:g}): ",
        feature_ranges["건축년도"]["min"],
        feature_ranges["건축년도"]["max"],
        integer=True,
    )

    return pd.DataFrame(
        [
            {
                "자치구명": district,
                "법정동명": dong,
                "건물면적(㎡)": area,
                "층": floor,
                "건축년도": built_year,
            }
        ],
        columns=["자치구명", "법정동명", "건물면적(㎡)", "층", "건축년도"],
    )


def predict_price(model: Any, apartment_info: pd.DataFrame) -> float:
    """입력된 아파트 정보로 예상 매매가(만원)를 계산합니다."""
    return float(model.predict(apartment_info)[0])


def format_price(price_in_ten_thousand_won: float) -> str:
    """만원 단위 금액을 억·만원 표기로 변환합니다."""
    rounded_price = max(0, int(round(price_in_ten_thousand_won)))
    eok, remainder = divmod(rounded_price, 10_000)
    return f"{eok:,}억 {remainder:,}만원"


def show_prediction(
    price: float,
    apartment_info: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    """예상 매매가와 단위 가격, 평가 오차 참고 범위를 출력합니다."""
    area = float(apartment_info.iloc[0]["건물면적(㎡)"])
    price_per_sqm = price / area
    price_per_pyeong = price_per_sqm * 3.3058
    evaluation_mae = float(metadata["evaluation_mae"])
    lower_bound = max(0.0, price - evaluation_mae)
    upper_bound = price + evaluation_mae

    print("\n예상 매매가:")
    print(f"- {format_price(price)} ({price:,.2f} 만원)")
    print(f"- ㎡당 가격: {price_per_sqm:,.2f} 만원/㎡")
    print(f"- 평당 가격: {price_per_pyeong:,.2f} 만원/평")
    print(
        f"- 오차 범위 참고: {format_price(lower_bound)} ~ "
        f"{format_price(upper_bound)} (평가 데이터 MAE 기준)"
    )
    print("2025년 서울시 실거래 데이터 기반 예측이며 실제 시세와 다를 수 있음")


def run_price_estimation(model: Any, metadata: dict[str, Any]) -> None:
    """기능 A인 예상 매매가 계산을 실행합니다."""
    apartment_info = collect_apartment_info(metadata)
    price = predict_price(model, apartment_info)
    show_prediction(price, apartment_info, metadata)


def main() -> None:
    """모델 파일을 불러오고 CLI 메뉴를 반복 실행합니다."""
    model, metadata = load_model_and_metadata()
    if model is None or metadata is None:
        return

    while True:
        print("\n메인 메뉴")
        print("1. 예상 매매가 계산")
        print("0. 종료")
        choice = input("메뉴를 선택하세요: ").strip()

        if choice == "1":
            run_price_estimation(model, metadata)
        elif choice == "0":
            print("프로그램을 종료합니다.")
            return
        else:
            print("잘못된 입력입니다. 1 또는 0을 입력해 주세요.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\n입력이 취소되었습니다.")

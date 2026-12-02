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


def calculate_loan_plan(
    estimated_price: float,
    ltv_percent: float,
    annual_interest_percent: float,
    loan_years: int,
    monthly_income: float,
) -> dict[str, float]:
    """예상 매매가와 대출 조건으로 자금 계획을 계산합니다."""
    loan_amount = estimated_price * ltv_percent / 100
    own_capital = estimated_price - loan_amount
    payment_count = loan_years * 12
    monthly_rate = annual_interest_percent / 12 / 100

    if loan_amount == 0:
        monthly_payment = 0.0
    elif monthly_rate == 0:
        monthly_payment = loan_amount / payment_count
    else:
        rate_factor = (1 + monthly_rate) ** payment_count
        monthly_payment = loan_amount * monthly_rate * rate_factor / (rate_factor - 1)

    total_repayment = monthly_payment * payment_count
    total_interest = total_repayment - loan_amount
    repayment_to_income_percent = monthly_payment / monthly_income * 100

    return {
        "estimated_price": estimated_price,
        "loan_amount": loan_amount,
        "own_capital": own_capital,
        "monthly_payment": monthly_payment,
        "total_interest": total_interest,
        "repayment_to_income_percent": repayment_to_income_percent,
    }


def show_loan_plan(loan_plan: dict[str, float]) -> None:
    """자금 계획 결과와 상환 부담 안내를 출력합니다."""
    print("\n자금 계획 결과:")
    print(f"- 예상 매매가: {format_price(loan_plan['estimated_price'])}")
    print(f"- 대출금: {format_price(loan_plan['loan_amount'])}")
    print(f"- 필요한 자기자본: {format_price(loan_plan['own_capital'])}")
    print(f"- 월 상환액: {loan_plan['monthly_payment']:,.2f} 만원")
    print(f"- 총 이자: {loan_plan['total_interest']:,.2f} 만원")
    print(f"- 소득 대비 상환 비율: {loan_plan['repayment_to_income_percent']:.2f}%")
    if loan_plan["repayment_to_income_percent"] > 40:
        print("소득 대비 상환 부담이 큽니다(참고: 은행권 DSR 규제 기준 40%)")
    else:
        print("상환 부담이 감당 가능한 수준입니다")
    print("실제 대출 한도·금리는 금융기관 심사와 규제에 따라 다를 수 있음")


def run_financial_planning(model: Any, metadata: dict[str, Any]) -> None:
    """기능 B에 필요한 아파트 정보와 금융 조건을 입력받아 자금 계획을 계산합니다."""
    apartment_info = collect_apartment_info(metadata)
    estimated_price = predict_price(model, apartment_info)
    print(f"\n예상 매매가: {format_price(estimated_price)}")

    ltv_percent = read_number("대출 비율 LTV(%) (0~80): ", 0, 80)
    annual_interest_percent = read_number("연 금리(%) (0~20): ", 0, 20)
    loan_years = read_number("대출 기간(년) (1~50): ", 1, 50, integer=True)
    monthly_income = read_number("월 소득(만원) (1~100000): ", 1, 100000)

    loan_plan = calculate_loan_plan(
        estimated_price,
        ltv_percent,
        annual_interest_percent,
        loan_years,
        monthly_income,
    )
    show_loan_plan(loan_plan)


def judge_listing_price(
    listing_price: float,
    estimated_price: float,
    evaluation_mae: float,
) -> tuple[float, float, str]:
    """호가와 모델 예측가 차이를 평가 데이터 MAE 기준으로 판정합니다."""
    difference = listing_price - estimated_price
    difference_percent = difference / estimated_price * 100

    # 평가 데이터의 평균 절대 오차를 기준으로 호가의 적정성을 판단합니다.
    if difference > evaluation_mae:
        judgment = "고평가(비싸게 나온 매물)"
    elif difference < -evaluation_mae:
        judgment = "저평가(싸게 나온 매물)"
    else:
        judgment = "적정 가격"

    return difference, difference_percent, judgment


def show_listing_price_judgment(
    listing_price: float,
    estimated_price: float,
    difference: float,
    difference_percent: float,
    judgment: str,
    apartment_info: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    """호가 판정과 자치구 평균 대비 ㎡당 가격을 출력합니다."""
    area = float(apartment_info.iloc[0]["건물면적(㎡)"])
    district = str(apartment_info.iloc[0]["자치구명"])
    listing_price_per_sqm = listing_price / area
    district_average_per_sqm = float(
        metadata["district_avg_price_per_sqm"][district]
    )
    district_difference_percent = (
        listing_price_per_sqm / district_average_per_sqm - 1
    ) * 100
    evaluation_mae = float(metadata["evaluation_mae"])
    difference_sign = "+" if difference >= 0 else "-"
    difference_percent_sign = "+" if difference_percent >= 0 else ""

    print("\n매물 가격 적정성 판단:")
    print(f"- 매물 호가: {format_price(listing_price)}")
    print(f"- 예상 매매가: {format_price(estimated_price)}")
    print(
        f"- 차이(호가 − 예상가): {difference_sign}"
        f"{format_price(abs(difference))} "
        f"({difference_percent_sign}{difference_percent:.2f}%)"
    )
    print(f"- 판정 결과: {judgment}")
    print(f"- 판정 기준: ±{format_price(evaluation_mae)} (평가 데이터 MAE)")
    print(f"- 매물 ㎡당 가격: {listing_price_per_sqm:,.2f} 만원/㎡")
    print(f"- {district} 평균 ㎡당 가격: {district_average_per_sqm:,.2f} 만원/㎡")
    if district_difference_percent > 0:
        print(f"- 자치구 평균보다 {district_difference_percent:.2f}% 높음")
    elif district_difference_percent < 0:
        print(f"- 자치구 평균보다 {abs(district_difference_percent):.2f}% 낮음")
    else:
        print("- 자치구 평균과 동일한 수준")
    print("모델 예측 기반 참고용이며 실제 거래 시 현장 확인 필요")


def run_listing_price_judgment(model: Any, metadata: dict[str, Any]) -> None:
    """기능 C의 아파트 정보와 호가를 입력받아 적정성을 판단합니다."""
    apartment_info = collect_apartment_info(metadata)
    listing_price = read_number("부동산 매물 호가(만원) (1~5000000): ", 1, 5_000_000)
    estimated_price = predict_price(model, apartment_info)
    difference, difference_percent, judgment = judge_listing_price(
        listing_price,
        estimated_price,
        float(metadata["evaluation_mae"]),
    )
    show_listing_price_judgment(
        listing_price,
        estimated_price,
        difference,
        difference_percent,
        judgment,
        apartment_info,
        metadata,
    )


def main() -> None:
    """모델 파일을 불러오고 CLI 메뉴를 반복 실행합니다."""
    model, metadata = load_model_and_metadata()
    if model is None or metadata is None:
        return

    while True:
        print("\n메인 메뉴")
        print("1. 예상 매매가 계산")
        print("2. 자금 계획 계산")
        print("3. 매물 가격 적정성 판단")
        print("0. 종료")
        choice = input("메뉴를 선택하세요: ").strip()

        if choice == "1":
            run_price_estimation(model, metadata)
        elif choice == "2":
            run_financial_planning(model, metadata)
        elif choice == "3":
            run_listing_price_judgment(model, metadata)
        elif choice == "0":
            print("프로그램을 종료합니다.")
            return
        else:
            print("잘못된 입력입니다. 0~3 중에서 입력해 주세요.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\n입력이 취소되었습니다.")

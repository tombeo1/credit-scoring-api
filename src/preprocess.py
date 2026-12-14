import numpy as np
import pandas as pd

TARGET = "SeriousDlqin2yrs"
LATE_COLS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "NumberOfTime60-89DaysPastDueNotWorse",
]


def clean_features(X: pd.DataFrame) -> pd.DataFrame:
    """Làm sạch các cột đầu vào. Dùng chung cho lúc huấn luyện và lúc chạy API."""
    X = X.copy()
    # Mã đặc biệt 96/98 ở các cột trễ hạn -> coi như thiếu (NaN)
    for col in LATE_COLS:
        X[col] = X[col].where(X[col] < 90)
    # Cắt các giá trị ngoại lai cực lớn (ngưỡng chọn tạm, có thể chỉnh sau)
    X["RevolvingUtilizationOfUnsecuredLines"] = X[
        "RevolvingUtilizationOfUnsecuredLines"
    ].clip(upper=3)
    X["DebtRatio"] = X["DebtRatio"].clip(upper=10)
    return X


def load_training_data(path: str):
    """Đọc file CSV, bỏ dòng tuổi không hợp lệ, trả về (X, y)."""
    df = pd.read_csv(path, index_col=0)
    df = df[df["age"] >= 18]
    y = df[TARGET]
    X = clean_features(df.drop(columns=[TARGET]))
    return X, y
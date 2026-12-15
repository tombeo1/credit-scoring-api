import pandas as pd

from src.preprocess import TARGET, clean_features, load_training_data


def make_row(overrides=None):
    row = {
        "RevolvingUtilizationOfUnsecuredLines": 0.3,
        "age": 35,
        "NumberOfTime30-59DaysPastDueNotWorse": 0,
        "DebtRatio": 0.3,
        "MonthlyIncome": 6000.0,
        "NumberOfOpenCreditLinesAndLoans": 8,
        "NumberOfTimes90DaysLate": 0,
        "NumberRealEstateLoansOrLines": 1,
        "NumberOfTime60-89DaysPastDueNotWorse": 0,
        "NumberOfDependents": 1,
    }
    row.update(overrides or {})
    return pd.DataFrame([row])


def test_special_codes_become_missing():
    X = clean_features(make_row({"NumberOfTimes90DaysLate": 98}))
    assert X["NumberOfTimes90DaysLate"].isna().all()


def test_normal_late_counts_are_kept():
    X = clean_features(make_row({"NumberOfTimes90DaysLate": 2}))
    assert X["NumberOfTimes90DaysLate"].iloc[0] == 2


def test_extreme_values_are_clipped():
    X = clean_features(
        make_row({"RevolvingUtilizationOfUnsecuredLines": 50708, "DebtRatio": 329664})
    )
    assert X["RevolvingUtilizationOfUnsecuredLines"].iloc[0] == 3
    assert X["DebtRatio"].iloc[0] == 10


def test_input_is_not_modified():
    original = make_row({"NumberOfTimes90DaysLate": 98})
    clean_features(original)
    assert original["NumberOfTimes90DaysLate"].iloc[0] == 98


def test_underage_rows_are_dropped(tmp_path):
    df = make_row()
    df = pd.concat([df, make_row({"age": 0})], ignore_index=True)
    df.insert(0, TARGET, [0, 1])
    path = tmp_path / "train.csv"
    df.to_csv(path)
    X, y = load_training_data(str(path))
    assert len(X) == 1
    assert (X["age"] >= 18).all()
from typing import Optional

from pydantic import BaseModel, Field


class CustomerInput(BaseModel):
    revolving_utilization: float = Field(ge=0, description="Ty le dung han muc the/vay tin chap")
    age: int = Field(ge=18, le=120)
    past_due_30_59: int = Field(ge=0, description="So lan tre han 30-59 ngay")
    debt_ratio: float = Field(ge=0, description="Ty le no tren thu nhap")
    monthly_income: Optional[float] = Field(default=None, ge=0)
    open_credit_lines: int = Field(ge=0)
    times_90_days_late: int = Field(ge=0, description="So lan tre han tu 90 ngay")
    real_estate_loans: int = Field(ge=0)
    past_due_60_89: int = Field(ge=0, description="So lan tre han 60-89 ngay")
    dependents: Optional[int] = Field(default=None, ge=0)


class PredictionOutput(BaseModel):
    probability_of_default: float


# Ten truong trong API -> ten cot ma mo hinh da hoc
FIELD_TO_FEATURE = {
    "revolving_utilization": "RevolvingUtilizationOfUnsecuredLines",
    "age": "age",
    "past_due_30_59": "NumberOfTime30-59DaysPastDueNotWorse",
    "debt_ratio": "DebtRatio",
    "monthly_income": "MonthlyIncome",
    "open_credit_lines": "NumberOfOpenCreditLinesAndLoans",
    "times_90_days_late": "NumberOfTimes90DaysLate",
    "real_estate_loans": "NumberRealEstateLoansOrLines",
    "past_due_60_89": "NumberOfTime60-89DaysPastDueNotWorse",
    "dependents": "NumberOfDependents",
}
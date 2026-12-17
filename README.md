# Credit Scoring API

Dịch vụ chấm điểm tín dụng: nhận thông tin một khách hàng, trả về xác suất bị nợ xấu (trễ hạn từ 90 ngày) trong 2 năm. Có giao diện web, API REST, theo dõi thí nghiệm bằng MLflow và đóng gói Docker.

![Giao diện]("C:\Users\dda\Documents\projects\credit-scoring-api\Screenshot app.png")

## Kết quả mô hình

Dữ liệu: [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) (150.000 khách hàng, khoảng 6,7% nợ xấu). Chia 80/20, đánh giá trên 20% chưa từng thấy.

| Mô hình | AUC | KS |
|---|---|---|
| Logistic Regression | 0,8569 | 0,5631 |
| XGBoost (n_estimators=300 , max_depth = 4) | 0,8700 | 0,5875 |

Mô hình XGBoost được lưu và dùng trong API. Dữ liệu mất cân bằng nên dùng AUC và KS thay cho accuracy.

## Xử lý dữ liệu

- Loại dòng có tuổi dưới 18 (1 dòng có tuổi bằng 0).
- Các giá trị 96 và 98 ở ba cột số lần trễ hạn nghi là mã đặc biệt, chuyển thành giá trị thiếu.
- Cắt giá trị cực lớn ở tỷ lệ dùng hạn mức (tối đa 3) và tỷ lệ nợ trên thu nhập (tối đa 10).
- Cùng một hàm làm sạch được dùng cho huấn luyện và cho API.

## Cấu trúc

```
app/      FastAPI (main.py, schemas.py) và giao diện web (static/index.html)
src/      preprocess.py, train.py
tests/    pytest cho tiền xử lý và API
models/   model.joblib
notebooks/01_eda.ipynb
Dockerfile
```

## Cách chạy

Tải `cs-training.csv` từ Kaggle vào thư mục `data/` (dữ liệu không đưa lên repo).

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
python -m src.train           # huấn luyện, ghi lại bằng MLflow
uvicorn app.main:app --reload # mở http://127.0.0.1:8000
python -m pytest -v           # chạy test
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Chạy bằng Docker:

```bash
docker build -t credit-scoring-api .
docker run --rm -p 8000:8000 credit-scoring-api
```

## API

`POST /predict`

```json
{"revolving_utilization": 0.3, "age": 35, "past_due_30_59": 0, "debt_ratio": 0.3,
 "monthly_income": 6000, "open_credit_lines": 8, "times_90_days_late": 0,
 "real_estate_loans": 1, "past_due_60_89": 0, "dependents": 1}
```
trả về `{"probability_of_default": 0.0xxx}`. Tài liệu tương tác tại `/docs`. `GET /health` để kiểm tra dịch vụ.



FROM python:3.14-slim

WORKDIR /app

# xgboost can thu vien OpenMP tren Linux
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ src/
COPY app/ app/
COPY src/ src/
COPY app/ app/
COPY static/ static/
COPY models/ models/
COPY models/ models/

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
COPY static/ static/

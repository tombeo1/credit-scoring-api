from contextlib import asynccontextmanager
from pathlib import Path
from fastapi.responses import FileResponse
import joblib
import pandas as pd
from fastapi import FastAPI

from app.schemas import FIELD_TO_FEATURE, CustomerInput, PredictionOutput
from src.preprocess import clean_features

MODEL_PATH = "models/model.joblib"
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Nap mo hinh mot lan khi dich vu khoi dong
    bundle = joblib.load(MODEL_PATH)
    state["model"] = bundle["model"]
    state["features"] = bundle["features"]
    yield
    state.clear()


app = FastAPI(title="Credit Scoring API", lifespan=lifespan)
@app.get("/", include_in_schema=False)
def home():
    html_path = Path(__file__).resolve().parent.parent / "static" / "index.html"
    return FileResponse(html_path)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionOutput)
def predict(customer: CustomerInput):
    row = {FIELD_TO_FEATURE[k]: v for k, v in customer.model_dump().items()}
    X = pd.DataFrame([row])[state["features"]].astype(float)
    X = clean_features(X)  # dung lai dung ham lam sach luc huan luyen
    prob = float(state["model"].predict_proba(X)[0, 1])
    return PredictionOutput(probability_of_default=round(prob, 4))
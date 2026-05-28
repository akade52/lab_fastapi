from fastapi import FastAPI, Depends
from pydantic import BaseModel
import joblib
import pandas as pd
import logging
from sqlalchemy.orm import Session

from app.database import get_db, Prediction

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="ML Models API", version="0.1.0")

class CarFeatures(BaseModel):
    make: str
    model_name: str
    year: int
    style: str = "Sedan"
    distance: float
    engine_capacity: float = 1.5

class PowerFeatures(BaseModel):
    AT: float
    R: float
    W: float
    H: float

car_model = None
power_model = None
try:
    car_model = joblib.load("/app/cars.joblib")
    power_model = joblib.load("/app/power.joblib")
    logger.info("✅ Модели загружены")
except Exception as e:
    logger.error(f"❌ Ошибка загрузки моделей: {e}")

@app.get("/")
def read_root():
    return {"message": "FastAPI ML Service is running"}

@app.post("/predict/car")
def predict_car(features: CarFeatures, db: Session = Depends(get_db)):
    if car_model is None:
        return {"error": "Car model not loaded"}
    input_df = pd.DataFrame([[features.year, features.distance, features.engine_capacity]])
    prediction = car_model.predict(input_df)[0]
    pred_db = Prediction(
        model_type="car",
        input_data=str(features.dict()),
        prediction=float(prediction)
    )
    db.add(pred_db)
    db.commit()
    db.refresh(pred_db)
    return {"model": "car", "prediction": round(float(prediction), 2), "id": pred_db.id}

@app.post("/predict/power")
def predict_power(features: PowerFeatures, db: Session = Depends(get_db)):
    if power_model is None:
        return {"error": "Power model not loaded"}
    input_df = pd.DataFrame([[features.AT, features.R, features.W, features.H]])
    prediction = power_model.predict(input_df)[0]
    pred_db = Prediction(
        model_type="power",
        input_data=str(features.dict()),
        prediction=float(prediction)
    )
    db.add(pred_db)
    db.commit()
    db.refresh(pred_db)
    return {"model": "power", "prediction": round(float(prediction), 2), "id": pred_db.id}

@app.get("/predictions")
def get_predictions(db: Session = Depends(get_db)):
    preds = db.query(Prediction).all()
    return [{"id": p.id, "model_type": p.model_type, "prediction": p.prediction} for p in preds]

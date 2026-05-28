from sqlalchemy.orm import Session
from .database import Prediction

def save_prediction(db: Session, model_type: str, input_data: str, prediction: float):
    log = Prediction(model_type=model_type, input_data=input_data, prediction=prediction)
    db.add(log)
    db.commit()
    db.refresh(log)
    return log

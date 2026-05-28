from pydantic import BaseModel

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

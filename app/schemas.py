from pydantic import BaseModel, Field
from typing import List

class EmailInput(BaseModel):
    text: str = Field(..., min_length=1, description="Email text to classify")

class BatchEmailInput(BaseModel):
    emails: List[str] = Field(..., max_length=100, description="List of email texts")

class PredictionResponse(BaseModel):
    text: str
    prediction: str  # "spam" or "ham"
    confidence: float
    
class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
    total: int

class ModelInfo(BaseModel):
    name: str
    version: str
    accuracy: float
    training_samples: int
    model_type: str

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
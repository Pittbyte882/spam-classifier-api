from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from app.schemas import (
    EmailInput, BatchEmailInput, PredictionResponse,
    BatchPredictionResponse, ModelInfo, HealthResponse
)
from app.model import classifier
from app.config import settings

app = FastAPI(
    title=settings.app_name,
    version=settings.version,
    description="ML-powered spam email detection API"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", tags=["Root"])
async def root():
    return {
        "message": "Spam Classifier API",
        "version": settings.version,
        "docs": "/docs"
    }

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check API health status"""
    return {
        "status": "healthy",
        "model_loaded": classifier.model is not None
    }

@app.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
async def predict_email(email: EmailInput):
    """
    Classify a single email as spam or ham
    
    - **text**: Email text to classify
    """
    try:
        result = classifier.predict(email.text)
        return result
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )

@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Predictions"])
async def predict_batch(batch: BatchEmailInput):
    """
    Classify multiple emails at once
    
    - **emails**: List of email texts (max 100)
    """
    if len(batch.emails) > settings.max_batch_size:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Batch size exceeds maximum of {settings.max_batch_size}"
        )
    
    try:
        results = classifier.predict_batch(batch.emails)
        return {
            "predictions": results,
            "total": len(results)
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {str(e)}"
        )

@app.get("/model/info", response_model=ModelInfo, tags=["Model"])
async def get_model_info():
    """Get information about the current model"""
    if not classifier.metadata:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model metadata not found"
        )
    
    return classifier.metadata
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    app_name: str = "Spam Classifier API"
    version: str = "1.0.0"
    model_path: str = "models/spam_classifier.joblib"
    vectorizer_path: str = "models/vectorizer.joblib"
    max_batch_size: int = 100
    
    class Config:
        env_file = ".env"

settings = Settings()
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd
from pathlib import Path
from app.config import settings

class SpamClassifier:
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.metadata = {}
        self.load_model()
    
    def train(self, texts: list, labels: list):
        """Train the spam classifier"""
        # Create TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(max_features=3000, stop_words='english')
        X = self.vectorizer.fit_transform(texts)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, labels, test_size=0.2, random_state=42
        )
        
        # Train model
        self.model = MultinomialNB()
        self.model.fit(X_train, y_train)
        
        # Calculate accuracy
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Store metadata
        self.metadata = {
            "name": "Spam Email Classifier",
            "version": settings.version,
            "accuracy": float(accuracy),
            "training_samples": len(texts),
            "model_type": "Multinomial Naive Bayes"
        }
        
        # Save model
        self.save_model()
        
        return accuracy
    
    def predict(self, text: str):
        """Predict if email is spam"""
        if not self.model or not self.vectorizer:
            raise ValueError("Model not loaded")
        
        # Vectorize
        X = self.vectorizer.transform([text])
        
        # Predict
        prediction = self.model.predict(X)[0]
        probabilities = self.model.predict_proba(X)[0]
        
        # Get confidence
        confidence = float(max(probabilities))
        
        return {
            "text": text,
            "prediction": "spam" if prediction == 1 else "ham",
            "confidence": confidence
        }
    
    def predict_batch(self, texts: list):
        """Predict multiple emails"""
        results = []
        for text in texts:
            results.append(self.predict(text))
        return results
    
    def save_model(self):
        """Save model and vectorizer"""
        Path("models").mkdir(exist_ok=True)
        joblib.dump(self.model, settings.model_path)
        joblib.dump(self.vectorizer, settings.vectorizer_path)
        joblib.dump(self.metadata, "models/metadata.joblib")
    
    def load_model(self):
        """Load model and vectorizer"""
        try:
            self.model = joblib.load(settings.model_path)
            self.vectorizer = joblib.load(settings.vectorizer_path)
            self.metadata = joblib.load("models/metadata.joblib")
        except FileNotFoundError:
            print("Model not found. Training new model with sample data...")
            self.train_sample_model()
    
    def train_sample_model(self):
        """Train with sample data if no model exists"""
        # Sample spam and ham emails
        texts = [
            "Congratulations! You've won a $1000 gift card. Click here to claim!",
            "FREE MONEY!!! Click now to get rich quick!",
            "Buy cheap meds online. No prescription needed!",
            "You have been selected for a special offer. Act now!",
            "Claim your prize now! Limited time offer!",
            "Hey, can we meet for coffee tomorrow afternoon?",
            "The project report is attached. Please review by Friday.",
            "Thanks for your help with the presentation today.",
            "Reminder: Team meeting at 3 PM in conference room B.",
            "Looking forward to our call next week. Best regards.",
            "WINNER! You've been chosen! Click here now!",
            "Lose weight fast with this one weird trick!",
            "Make money from home! No experience needed!",
            "Can you send me the updated budget spreadsheet?",
            "Happy birthday! Hope you have a great day!",
            "Meeting rescheduled to 2 PM tomorrow.",
            "Please find the invoice attached for your review.",
            "GET RICH QUICK! Invest now!",
            "Your account has been compromised. Click here immediately!",
            "See you at the conference next month!"
        ]
        
        labels = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0]
        # 1 = spam, 0 = ham
        
        self.train(texts, labels)

# Initialize classifier
classifier = SpamClassifier()
# Spam Email Classifier API

A production-ready REST API for real-time spam email detection using machine learning.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.5-orange)

## Features

- **Real-time Predictions**: Classify emails as spam or ham instantly
- **Batch Processing**: Process multiple emails in one request (up to 100)
- **High Accuracy**: Trained Naive Bayes model with TF-IDF vectorization
- **RESTful API**: Clean, documented endpoints with OpenAPI/Swagger
- **Model Versioning**: Track model metadata and performance
- **Docker Support**: Containerized for easy deployment
- **Comprehensive Tests**: Full test coverage with pytest
- **Production Ready**: Error handling, validation, health checks

## Tech Stack

- **Python 3.11+**
- **FastAPI** - Modern web framework
- **scikit-learn** - ML model training
- **TF-IDF Vectorization** - Text feature extraction
- **Multinomial Naive Bayes** - Classification algorithm
- **Pydantic** - Data validation
- **pytest** - Testing framework
- **Docker** - Containerization

## Installation

### Local Setup
```bash
# Clone repository
git clone https://github.com/Pittbyte882/spam-classifier-api.git
cd spam-classifier-api

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the API
uvicorn app.main:app --reload
```

### Docker Setup
```bash
# Build image
docker build -t spam-classifier-api .

# Run container
docker run -p 8000:8000 spam-classifier-api
```

## API Documentation

Once running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## API Endpoints

### `POST /predict`
Classify a single email

**Request:**
```json
{
  "text": "Congratulations! You've won $1000!"
}
```

**Response:**
```json
{
  "text": "Congratulations! You've won $1000!",
  "prediction": "spam",
  "confidence": 0.95
}
```

### `POST /predict/batch`
Classify multiple emails

**Request:**
```json
{
  "emails": [
    "WIN FREE MONEY NOW!!!",
    "Meeting at 3 PM tomorrow",
    "Can you review this document?"
  ]
}
```

**Response:**
```json
{
  "predictions": [
    {
      "text": "WIN FREE MONEY NOW!!!",
      "prediction": "spam",
      "confidence": 0.98
    },
    {
      "text": "Meeting at 3 PM tomorrow",
      "prediction": "ham",
      "confidence": 0.92
    },
    {
      "text": "Can you review this document?",
      "prediction": "ham",
      "confidence": 0.89
    }
  ],
  "total": 3
}
```

### `GET /model/info`
Get model metadata

**Response:**
```json
{
  "name": "Spam Email Classifier",
  "version": "1.0.0",
  "accuracy": 0.85,
  "training_samples": 20,
  "model_type": "Multinomial Naive Bayes"
}
```

### `GET /health`
Health check endpoint

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

## Testing
```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=app tests/

# Run specific test
pytest tests/test_api.py::test_predict_spam
```

## Project Structure
```
spam-classifier-api/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI application
│   ├── model.py         # ML model logic
│   ├── schemas.py       # Pydantic models
│   └── config.py        # Configuration
├── models/              # Saved models (auto-generated)
├── tests/
│   └── test_api.py      # API tests
├── requirements.txt
├── Dockerfile
├── .gitignore
└── README.md
```

## Model Details

### Algorithm
- **Multinomial Naive Bayes** - Effective for text classification
- **TF-IDF Vectorization** - Converts text to numerical features
- **3000 features** - Most important words extracted
- **English stop words removed** - Improves accuracy

### Training Data
The model is trained on sample spam/ham emails. For production use, train on a larger dataset like:
- [SpamAssassin Public Corpus](https://spamassassin.apache.org/old/publiccorpus/)
- [Enron Email Dataset](https://www.cs.cmu.edu/~enron/)
- [SMS Spam Collection](https://archive.ics.uci.edu/ml/datasets/sms+spam+collection)

### Performance
- **Accuracy**: ~85% on sample data
- **Inference Time**: <50ms per email
- **Batch Support**: Up to 100 emails per request

## Deployment

### Railway
```bash
# Install Railway CLI
npm i -g @railway/cli

# Login
railway login

# Deploy
railway up
```

### Render

1. Connect GitHub repository
2. Select "Web Service"
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`

### Docker Hub
```bash
# Build and tag
docker build -t yourusername/spam-classifier-api .

# Push to Docker Hub
docker push yourusername/spam-classifier-api
```

## Usage Examples

### Python
```python
import requests

# Single prediction
response = requests.post(
    "http://localhost:8000/predict",
    json={"text": "You've won a prize! Click here!"}
)
print(response.json())

# Batch prediction
response = requests.post(
    "http://localhost:8000/predict/batch",
    json={"emails": ["spam email", "legitimate email"]}
)
print(response.json())
```

### cURL
```bash
# Single prediction
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "FREE MONEY!!!"}'

# Batch prediction
curl -X POST "http://localhost:8000/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{"emails": ["spam text", "ham text"]}'
```

### JavaScript
```javascript
// Single prediction
fetch('http://localhost:8000/predict', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ text: 'You won a prize!' })
})
.then(res => res.json())
.then(data => console.log(data));
```

## Future Enhancements

- [ ] Train on larger dataset (10k+ emails)
- [ ] Add more ML models (SVM, Random Forest)
- [ ] Model A/B testing framework
- [ ] Rate limiting per API key
- [ ] User authentication
- [ ] Model retraining endpoint
- [ ] Prometheus metrics
- [ ] Email attachment scanning
- [ ] Multi-language support

## Contributing

Contributions welcome! Please open an issue or submit a pull request.

## License

MIT License

## Contact

**Crystal Pittman**
- Portfolio: [crystalpittman.tech](https://crystalpittman.tech)
- GitHub: [@Pittbyte882](https://github.com/Pittbyte882)
- LinkedIn: [Crystal Pittman](https://www.linkedin.com/in/crystal-pittman)

---

Built with FastAPI and scikit-learn 🚀
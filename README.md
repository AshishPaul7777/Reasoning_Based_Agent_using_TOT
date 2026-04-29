# Project Aegis — Intelligence System

AI-powered chatbot analytics platform combining time-series forecasting, anomaly detection, churn prediction, and an intelligent business advisor using Tree-of-Thought reasoning + ReAct agent loop — all powered by Google Gemini.

---

## Features

| Module | Description |
|---|---|
| **Traffic Forecasting** | Prophet-based daily/weekly forecast with LLM interpretation and risk scoring |
| **Anomaly Detection** | Isolation Forest (numerical) + LLM Z-Score (semantic) multi-layer detection |
| **Churn Prediction** | Hybrid pipeline: LLM behavioral profiling + Random Forest classifier |
| **Business Advisor** | Tree-of-Thought planning + ReAct agent loop with full reasoning trace |

---

## Project Structure

```
Reasoning_Based_Agent/
├── backend/                  FastAPI backend
│   ├── app/
│   │   ├── api/v1/           Route definitions
│   │   ├── controllers/      Request orchestration
│   │   ├── services/         Business logic
│   │   ├── agents/           ToT + ReAct + tools
│   │   ├── models/schemas/   Pydantic models
│   │   └── utils/            Data generator, metrics
│   ├── run.py
│   └── requirements.txt
├── frontend/                 Streamlit UI
│   ├── Home.py
│   ├── pages/
│   └── requirements.txt
├── .env                      Your environment variables (not committed)
├── .env.example              Template
└── .gitignore
```

---

## Prerequisites

- Python 3.10 or higher
- A [Google Gemini API key](https://aistudio.google.com/app/apikey)
- Git Bash (or any terminal)

---

## Setup

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd Reasoning_Based_Agent
```

### 2. Create a virtual environment

```bash
python -m venv mine
source mine/Scripts/activate        # Git Bash on Windows
# source mine/bin/activate          # macOS / Linux
```

### 3. Install dependencies

```bash
pip install -r backend/requirements.txt
pip install -r frontend/requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and fill in your values:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash-lite
APP_ENV=development
LOG_LEVEL=INFO
```

---

## Running the Application

Open **two terminals**, both with the venv activated (`source mine/Scripts/activate`).

### Terminal 1 — Backend (FastAPI)

```bash
cd backend
python run.py
```

API runs at: `http://localhost:8080`
Swagger docs: `http://localhost:8080/docs`

### Terminal 2 — Frontend (Streamlit)

```bash
cd frontend
streamlit run Home.py
```

UI runs at: `http://localhost:8501`

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/v1/forecast/` | Run traffic forecast |
| POST | `/api/v1/anomaly/detect` | Detect anomalies in conversation logs |
| POST | `/api/v1/churn/predict` | Predict user churn risk |
| POST | `/api/v1/advisor/ask` | Ask the business advisor |
| GET | `/health` | Health check |

---

## Available Gemini Models

Set `GEMINI_MODEL` in `.env` to switch models without changing any code:

| Model | Notes |
|---|---|
| `gemini-2.5-flash-lite` | Default — fast, good free tier quota |
| `gemini-1.5-flash` | High free tier quota (1500 req/day) |
| `gemini-2.0-flash` | Faster and newer |
| `gemini-1.5-pro` | Most capable, lower quota |

---

## Rate Limits (Free Tier)

The system handles 429 rate limit errors automatically with exponential backoff (retries up to 4 times). If you hit daily limits, either wait or upgrade your Gemini API plan.

---

## Running Tests

```bash
cd backend
python -m pytest tests/ -v
```

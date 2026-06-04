# 🤖 HR Chatbot — AI-Powered Resume Screening & Q&A System

> Built with Python · LangChain · HuggingFace · FastAPI · Docker · CI/CD

---

## 📌 What This Project Does

An end-to-end AI system that automates HR resume screening and answers HR-related questions using Generative AI.

| Feature | Description |
|---|---|
| 📄 Resume Parsing | Extracts text + entities from PDF resumes using spaCy NLP |
| 🎯 Resume Screening | Matches resume vs job description using TF-IDF + Cosine Similarity |
| 🤗 Skill Classification | Zero-shot classification via HuggingFace BART model |
| 💬 HR Chatbot | Conversational Q&A powered by LangChain + OpenAI GPT |
| 😊 Sentiment Analysis | Analyzes candidate response tone using DistilBERT |
| 🧠 Fine-Tuning | BERT fine-tuned on HR qualification data using PyTorch |
| 🚀 REST API | Full FastAPI backend with Swagger docs |
| 🐳 Docker | Containerized and production-ready |
| ⚙️ CI/CD | GitHub Actions pipeline for automated testing and build |

---

## 🗂️ Project Structure

```
hr-chatbot/
│
├── app/
│   ├── main.py              # FastAPI app — all routes
│   ├── resume_parser.py     # PDF parsing + spaCy NER
│   ├── screening.py         # TF-IDF + HuggingFace screening
│   ├── chatbot.py           # LangChain + GPT conversational AI
│   └── sentiment.py         # HuggingFace sentiment analysis
│
├── models/
│   └── fine_tune.py         # BERT fine-tuning on HR data (PyTorch)
│
├── notebooks/
│   └── exploration.ipynb    # EDA, ML experiments, visualizations
│
├── tests/
│   └── test_app.py          # Pytest unit tests
│
├── .github/
│   └── workflows/
│       └── ci-cd.yml        # GitHub Actions CI/CD pipeline
│
├── Dockerfile               # Docker containerization
├── docker-compose.yml       # Multi-service Docker setup
├── requirements.txt         # All Python dependencies
└── README.md
```

---

## 🛠️ Tech Stack (All Fujitsu Keywords Covered)

| Category | Tools Used |
|---|---|
| **Generative AI** | OpenAI GPT-3.5, LangChain, Zero-Shot Classification |
| **NLP** | spaCy, HuggingFace Transformers, TF-IDF, Sentiment Analysis |
| **Deep Learning** | PyTorch, BERT Fine-Tuning, DistilBERT, BART |
| **ML** | Scikit-learn, Cosine Similarity, TF-IDF Vectorizer |
| **LLMs & Frameworks** | LangChain, HuggingFace, OpenAI, AutoGen-ready |
| **Deployment** | FastAPI, Docker, Docker Compose |
| **MLOps & CI/CD** | GitHub Actions, Docker, pytest |
| **Data Processing** | Pandas, NumPy, PyMuPDF |
| **Python** | Python 3.10, REST APIs, OOP |

---

## ⚡ Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/Sakshi-Vharkat/hr-chatbot.git
cd hr-chatbot
```

### 2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 4. Set environment variables
```bash
# Create .env file
echo "OPENAI_API_KEY=your-key-here" > .env
```

### 5. Run the API
```bash
uvicorn app.main:app --reload
```

### 6. Open Swagger UI
```
http://localhost:8000/docs
```

---

## 🐳 Run with Docker

```bash
# Build and run
docker-compose up --build

# API will be live at:
http://localhost:8000
```

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Health check |
| POST | `/upload-resume` | Upload PDF resume → extract text |
| POST | `/screen-resume` | Screen resume against job description |
| POST | `/chat` | Ask HR questions (GPT-powered) |
| POST | `/sentiment` | Analyze candidate response sentiment |

### Example — Screen a Resume
```bash
curl -X POST http://localhost:8000/screen-resume \
  -H "Content-Type: application/json" \
  -d '{
    "resume_text": "5 years Python, ML, NLP, LangChain, Docker, AWS",
    "job_description": "GenAI Engineer: Python, LangChain, NLP, Docker, MLOps"
  }'
```

**Response:**
```json
{
  "similarity_score": 72.4,
  "keyword_match_percent": 80.0,
  "matched_keywords": ["python", "langchain", "docker", "nlp"],
  "overall_score": 76.2,
  "recommendation": "SHORTLIST ✅",
  "reason": "Strong match with job requirements"
}
```

---

## 🧠 Model Fine-Tuning

Fine-tune BERT on custom HR qualification data:
```bash
python models/fine_tune.py
```
Saves model to `models/hr_classifier/` — ready for inference.

---

## ✅ Run Tests

```bash
pytest tests/ -v
```

---

## 🔮 What I Would Add Next

- **RAG (Retrieval Augmented Generation)** — Let chatbot search company HR policy docs
- **Kubernetes deployment** — Scale API across multiple pods
- **AWS/GCP deployment** — Host on cloud with auto-scaling
- **Streamlit UI** — Simple web interface for HR team
- **Bias detection** — Flag potentially biased screening results (AI Ethics)

---

## 👩‍💻 Author

**Sakshi Vharkat**
- GitHub: [@Sakshi-Vharkat](https://github.com/Sakshi-Vharkat)
- LinkedIn: [sakshi-vharakat](https://www.linkedin.com/in/sakshi-vharakat)
- Email: sakshivharakat07@gmail.com

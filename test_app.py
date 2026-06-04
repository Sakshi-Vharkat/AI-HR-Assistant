"""
Tests for HR Chatbot API
Covers: CI/CD, Testing, MLOps
"""

from fastapi.testclient import TestClient
from app.main import app
from app.screening import compute_similarity_score, extract_keywords
from app.sentiment import analyze_sentiment

client = TestClient(app)


def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert "running" in response.json()["message"].lower()


def test_similarity_score():
    resume = "Python machine learning NLP deep learning TensorFlow"
    jd = "Python ML engineer with NLP and deep learning experience"
    score = compute_similarity_score(resume, jd)
    assert 0 <= score <= 100
    assert score > 30  # Should have decent similarity


def test_sentiment_positive():
    result = analyze_sentiment("I am very excited and passionate about this opportunity!")
    assert "sentiment" in result
    assert result["sentiment"] == "POSITIVE"


def test_sentiment_short_text():
    result = analyze_sentiment("ok")
    assert "error" in result


def test_keyword_extraction():
    text = "Python machine learning engineer with deep learning NLP experience"
    keywords = extract_keywords(text)
    assert isinstance(keywords, list)


def test_chat_endpoint():
    response = client.post("/chat", json={
        "question": "What skills are needed for a GenAI role?",
        "context": ""
    })
    assert response.status_code == 200
    assert "answer" in response.json()


def test_screen_resume():
    response = client.post("/screen-resume", json={
        "resume_text": "5 years Python, machine learning, NLP, LangChain, Docker, AWS",
        "job_description": "GenAI Engineer: Python, LangChain, NLP, Docker, AWS, MLOps"
    })
    assert response.status_code == 200
    data = response.json()
    assert "recommendation" in data
    assert "overall_score" in data

"""
Sentiment Analysis Module
Uses: HuggingFace Transformers — BERT-based sentiment model
Covers: NLP, HuggingFace, Deep Learning, Text Classification
"""

from transformers import pipeline

# Load HuggingFace sentiment pipeline
# Model: distilbert fine-tuned on SST-2
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

# Emotion detection pipeline
emotion_pipeline = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    return_all_scores=True
)


def analyze_sentiment(text: str) -> dict:
    """
    Analyze sentiment of candidate response text.
    Covers: HuggingFace, NLP, Deep Learning, Text Classification
    """
    if not text or len(text.strip()) < 3:
        return {"error": "Text too short for analysis"}

    # Basic sentiment (Positive / Negative)
    sentiment = sentiment_pipeline(text[:512])[0]

    # Emotion breakdown
    try:
        emotions_raw = emotion_pipeline(text[:512])[0]
        emotions = {
            item["label"]: round(item["score"] * 100, 1)
            for item in sorted(emotions_raw, key=lambda x: x["score"], reverse=True)
        }
        top_emotion = max(emotions_raw, key=lambda x: x["score"])["label"]
    except:
        emotions = {}
        top_emotion = "neutral"

    # HR interpretation
    sentiment_label = sentiment["label"]
    confidence = round(sentiment["score"] * 100, 1)

    if sentiment_label == "POSITIVE" and confidence > 70:
        hr_note = "Candidate seems enthusiastic and confident."
    elif sentiment_label == "NEGATIVE" and confidence > 70:
        hr_note = "Candidate seems stressed or negative — probe further."
    else:
        hr_note = "Candidate response is neutral — normal interview behavior."

    return {
        "text": text[:100] + "..." if len(text) > 100 else text,
        "sentiment": sentiment_label,
        "confidence_percent": confidence,
        "top_emotion": top_emotion,
        "emotion_scores": emotions,
        "hr_note": hr_note
    }

"""
Resume Screening Module
Uses: HuggingFace Transformers, Scikit-learn TF-IDF, Cosine Similarity
Covers: NLP, Machine Learning, Model Fine-Tuning, HuggingFace
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline
import numpy as np

# ── HuggingFace Zero-Shot Classifier ──────────────────────
# Covers: HuggingFace, LLMs, NLP
classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)

# ── Skill Categories for Classification ───────────────────
SKILL_LABELS = [
    "Python programming",
    "Machine Learning",
    "Deep Learning",
    "Natural Language Processing",
    "Data Analysis",
    "Cloud Computing",
    "MLOps and DevOps",
    "SQL and Databases"
]


def compute_similarity_score(resume_text: str, job_description: str) -> float:
    """
    TF-IDF + Cosine Similarity between resume and JD
    Covers: Machine Learning, NLP, Scikit-learn
    """
    vectorizer = TfidfVectorizer(stop_words="english")
    vectors = vectorizer.fit_transform([resume_text, job_description])
    score = cosine_similarity(vectors[0], vectors[1])[0][0]
    return round(float(score) * 100, 2)


def classify_resume_skills(resume_text: str) -> dict:
    """
    Zero-shot classification to identify skill categories
    Covers: HuggingFace, NLP, Generative AI
    """
    # Use first 512 chars for speed
    result = classifier(resume_text[:512], SKILL_LABELS, multi_label=True)
    skills_found = {
        label: round(score * 100, 1)
        for label, score in zip(result["labels"], result["scores"])
        if score > 0.3
    }
    return skills_found


def extract_keywords(text: str) -> list:
    """Extract top keywords using TF-IDF"""
    vectorizer = TfidfVectorizer(max_features=20, stop_words="english")
    try:
        vectorizer.fit_transform([text])
        return vectorizer.get_feature_names_out().tolist()
    except:
        return []


def screen_resume(resume_text: str, job_description: str) -> dict:
    """
    Full resume screening pipeline:
    1. Similarity score (TF-IDF + Cosine)
    2. Skill classification (HuggingFace Zero-Shot)
    3. Keyword match analysis
    4. Final recommendation
    """
    # Step 1: Similarity score
    similarity = compute_similarity_score(resume_text, job_description)

    # Step 2: Skill classification
    skills = classify_resume_skills(resume_text)

    # Step 3: Keyword match
    jd_keywords = extract_keywords(job_description)
    resume_lower = resume_text.lower()
    matched_keywords = [kw for kw in jd_keywords if kw in resume_lower]
    keyword_match_pct = round(len(matched_keywords) / max(len(jd_keywords), 1) * 100, 1)

    # Step 4: Final recommendation
    overall_score = (similarity * 0.5) + (keyword_match_pct * 0.5)

    if overall_score >= 60:
        recommendation = "SHORTLIST ✅"
        reason = "Strong match with job requirements"
    elif overall_score >= 40:
        recommendation = "MAYBE 🟡"
        reason = "Partial match — review manually"
    else:
        recommendation = "REJECT ❌"
        reason = "Low match with job requirements"

    return {
        "similarity_score": similarity,
        "keyword_match_percent": keyword_match_pct,
        "matched_keywords": matched_keywords,
        "skill_categories": skills,
        "overall_score": round(overall_score, 2),
        "recommendation": recommendation,
        "reason": reason
    }

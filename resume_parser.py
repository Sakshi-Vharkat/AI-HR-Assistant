"""
Resume Parser — Extracts text from PDF resumes
Uses: PyMuPDF (fitz), spaCy NLP for entity extraction
Covers: NLP, Data Processing
"""

import fitz  # PyMuPDF
import spacy
import re

# Load spaCy NLP model
# Run: python -m spacy download en_core_web_sm
try:
    nlp = spacy.load("en_core_web_sm")
except:
    nlp = None
    print("Warning: spaCy model not loaded. Run: python -m spacy download en_core_web_sm")


def extract_resume_text(pdf_bytes: bytes) -> str:
    """Extract raw text from PDF bytes"""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text.strip()


def extract_entities(text: str) -> dict:
    """
    Extract named entities from resume using spaCy NLP
    Returns: name, email, phone, skills, education
    """
    entities = {
        "name": "",
        "email": "",
        "phone": "",
        "skills": [],
        "education": []
    }

    # Email extraction
    email_match = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', text)
    if email_match:
        entities["email"] = email_match.group()

    # Phone extraction
    phone_match = re.search(r'(\+91[\s\-]?)?[6-9]\d{9}', text)
    if phone_match:
        entities["phone"] = phone_match.group()

    # spaCy NER for names and organizations
    if nlp:
        doc = nlp(text[:1000])  # Process first 1000 chars for speed
        for ent in doc.ents:
            if ent.label_ == "PERSON" and not entities["name"]:
                entities["name"] = ent.text
            if ent.label_ == "ORG":
                entities["education"].append(ent.text)

    # Skill keyword extraction
    skill_keywords = [
        "python", "machine learning", "deep learning", "nlp",
        "tensorflow", "pytorch", "sql", "power bi", "langchain",
        "hugging face", "docker", "aws", "azure", "gcp",
        "pandas", "numpy", "scikit-learn", "fastapi", "llm"
    ]
    text_lower = text.lower()
    entities["skills"] = [s for s in skill_keywords if s in text_lower]

    return entities


def parse_resume(pdf_bytes: bytes) -> dict:
    """Full pipeline: extract text + parse entities"""
    text = extract_resume_text(pdf_bytes)
    entities = extract_entities(text)
    return {
        "raw_text": text,
        "entities": entities
    }

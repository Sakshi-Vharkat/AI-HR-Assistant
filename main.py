"""
HR Chatbot — Resume Screening + Q&A
Built with: FastAPI, LangChain, HuggingFace, OpenAI GPT
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from app.resume_parser import extract_resume_text
from app.screening import screen_resume
from app.chatbot import ask_hr_question
from app.sentiment import analyze_sentiment
import uvicorn

app = FastAPI(
    title="HR Chatbot API",
    description="AI-powered Resume Screening and HR Q&A System",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Models ──────────────────────────────────────────────
class QuestionRequest(BaseModel):
    question: str
    context: str = ""

class ScreeningRequest(BaseModel):
    resume_text: str
    job_description: str

# ── Routes ──────────────────────────────────────────────

@app.get("/")
def root():
    return {"message": "HR Chatbot API is running!"}


@app.post("/upload-resume")
async def upload_resume(file: UploadFile = File(...)):
    """Upload a resume PDF and extract text"""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files accepted")
    content = await file.read()
    text = extract_resume_text(content)
    return {"filename": file.filename, "extracted_text": text}


@app.post("/screen-resume")
def screen(request: ScreeningRequest):
    """Screen a resume against a job description using NLP"""
    result = screen_resume(request.resume_text, request.job_description)
    return result


@app.post("/chat")
def chat(request: QuestionRequest):
    """Ask HR-related questions — powered by LangChain + GPT"""
    answer = ask_hr_question(request.question, request.context)
    return {"question": request.question, "answer": answer}


@app.post("/sentiment")
def sentiment(request: QuestionRequest):
    """Analyze sentiment of candidate responses"""
    result = analyze_sentiment(request.question)
    return result


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)

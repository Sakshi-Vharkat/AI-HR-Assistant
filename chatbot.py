"""
HR Chatbot — LangChain + OpenAI GPT
Covers: LangChain, LLMs, Generative AI, Conversational AI, Chatbot Development
"""

from langchain.chat_models import ChatOpenAI
from langchain.chains import LLMChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
import os

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your-api-key-here")

HR_PROMPT = PromptTemplate(
    input_variables=["history", "context", "question"],
    template="""
You are an expert HR assistant for a technology company.
Your job:
1. Answer HR questions about job roles and hiring
2. Evaluate candidate qualifications
3. Suggest interview questions
4. Give career guidance

Context (resume/JD if provided): {context}
Conversation History: {history}
Human: {question}
HR Assistant:"""
)

# In-memory conversation store
_memory_store = {}


def get_memory(session_id: str = "default") -> ConversationBufferMemory:
    if session_id not in _memory_store:
        _memory_store[session_id] = ConversationBufferMemory(
            memory_key="history",
            return_messages=False
        )
    return _memory_store[session_id]


def ask_hr_question(question: str, context: str = "", session_id: str = "default") -> str:
    """
    Ask the HR chatbot a question.
    Covers: LangChain, LLMs, Generative AI, Conversational AI
    """
    try:
        llm = ChatOpenAI(
            model_name="gpt-3.5-turbo",
            temperature=0.7,
            openai_api_key=OPENAI_API_KEY
        )

        memory = get_memory(session_id)

        chain = LLMChain(
            llm=llm,
            prompt=HR_PROMPT,
            memory=memory,
            verbose=False
        )

        response = chain.run(
            question=question,
            context=context
        )
        return response.strip()

    except Exception as e:
        # Fallback response if API key not set
        return fallback_response(question)


def fallback_response(question: str) -> str:
    """Rule-based fallback when OpenAI key is not configured"""
    q = question.lower()

    if "salary" in q:
        return "For a GenAI Engineer role in Pune, typical salary range is INR 8-18 LPA depending on experience (3-6 years)."
    elif "skill" in q or "requirement" in q:
        return "Key skills required: Python, LangChain, HuggingFace, LLMs, Docker, MLOps, NLP, and Cloud platforms (AWS/GCP/Azure)."
    elif "interview" in q:
        return "Common interview questions: 1) Explain fine-tuning vs RAG 2) How do you deploy an LLM? 3) What is LangChain used for? 4) Explain transformer architecture."
    elif "experience" in q:
        return "This role requires 3-6 years of experience in Generative AI, NLP, and ML model development."
    else:
        return "I am your HR assistant. I can help with: salary info, skill requirements, interview prep, and resume screening. What would you like to know?"

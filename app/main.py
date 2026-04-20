import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from app.rag import query_rag
from app.llm import LLMGenerator

app = FastAPI()

logger = logging.getLogger("uvicorn")
logger.setLevel(logging.INFO)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Thay bằng domain nếu cần
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryInput(BaseModel):
    question: str

llm_generator = LLMGenerator()

@app.post("/ask")
async def ask_question(input: QueryInput):
    logger.info(f"Received question: {input.question}")

    context = query_rag(input.question)
    logger.info(f"Retrieved context: {context[:500]}")

    answer = llm_generator.generate(input.question, context, temperature=0.2)

    logger.info(f"Generated answer: {answer[:500]}")

    return {"answer": answer.strip()}



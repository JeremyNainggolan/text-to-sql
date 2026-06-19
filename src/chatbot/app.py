# app.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import logging
from src.infer.run import initialize_system, process_prompt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Text-to-SQL API",
    version="1.0",
    description="Multi-GPU LLM + SLM Pipeline"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class SQLRequest(BaseModel):
    question: str
    evidence: str
    schema: str

class SQLResponse(BaseModel):
    final_sql: str

models = None

@app.on_event("startup")
def startup_event():
    global models
    logger.info("🚀 Loading models... (this may take a while)")
    models = initialize_system()
    logger.info("✅ Models loaded successfully")

@app.get("/")
def root():
    return {"status": "API is running"}

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/generate-sql", response_model=SQLResponse)
def generate_sql(request: SQLRequest):
    try:
        result = process_prompt(
            question=request.question,
            evidence=request.evidence,
            schema=request.schema,
            models=models
        )
        return SQLResponse(final_sql=result["final_sql"])
    except Exception as e:
        logger.exception("Error in generate_sql")
        raise HTTPException(status_code=500, detail=str(e))
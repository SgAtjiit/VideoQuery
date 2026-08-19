from fastapi import APIRouter, HTTPException
from backend.app.core.logging import logger
from backend.app.models.schemas import QARequest, QAResponse
from backend.app.services.rag_service import process_query

router = APIRouter()

@router.post("/qa", response_model=QAResponse)
def answer_question(payload: QARequest):
    """
    Q&A endpoint for conversational retrieval query execution.
    """
    if not payload.question.strip():
        logger.warning("Empty question received in QA request.")
        raise HTTPException(status_code=400, detail="Question string cannot be empty.")
    if not payload.namespace.strip():
        logger.warning("Empty namespace received in QA request.")
        raise HTTPException(status_code=400, detail="Video namespace must be provided.")

    logger.info(f"Executing RAG Q&A query on namespace '{payload.namespace}': '{payload.question}'")
    answer, sources = process_query(payload.question, payload.namespace, payload.chat_history)
    logger.info(f"RAG Q&A completed for namespace '{payload.namespace}'. Found {len(sources)} source segments.")
    return QAResponse(answer=answer, sources=sources)

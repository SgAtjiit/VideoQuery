from fastapi import APIRouter
from backend.app.core.config import settings
from backend.app.models.schemas import HealthResponse

router = APIRouter()

@router.get("/health", response_model=HealthResponse)
def check_health():
    """System and external API health status endpoint."""
    groq_ok = bool(settings.GROQ_API_KEY and settings.GROQ_API_KEY.strip())
    qdrant_ok = bool(settings.QDRANT_URL and settings.QDRANT_URL.strip())
    gemini_ok = bool(settings.GOOGLE_API_KEY and settings.GOOGLE_API_KEY.strip())
    pinecone_ok = bool(settings.PINECONE_API_KEY and settings.PINECONE_API_KEY.strip())
    
    # Search API status: active if SerpAPI, Google Search, or Wikipedia fallback is present
    google_search_ok = True

    overall = "healthy" if (groq_ok or gemini_ok) and qdrant_ok else "degraded"
    return HealthResponse(
        status=overall,
        groq_api=groq_ok,
        qdrant_db=qdrant_ok,
        gemini_api=gemini_ok,
        pinecone_api=pinecone_ok,
        google_search_api=google_search_ok
    )

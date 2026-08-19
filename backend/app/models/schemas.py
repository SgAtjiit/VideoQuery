from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class ProcessVideoRequest(BaseModel):
    url: str = Field(..., description="YouTube video URL")

class ProcessVideoResponse(BaseModel):
    success: bool
    video_id: Optional[str] = None
    video_title: Optional[str] = None
    namespace: Optional[str] = None
    chunks_count: int = 0
    message: str
    raw_transcript: Optional[str] = None
    polished_transcript: Optional[str] = None

class ChatMessage(BaseModel):
    role: str = Field(..., description="'user' or 'assistant'")
    content: str

class QARequest(BaseModel):
    question: str
    namespace: str
    chat_history: List[ChatMessage] = []

class SourceDoc(BaseModel):
    content: str
    metadata: Dict[str, Any] = {}

class QAResponse(BaseModel):
    answer: str
    sources: List[SourceDoc] = []

class Claim(BaseModel):
    text: str
    source_chunk: str
    timestamp: str = ""
    category: str = ""

class ExtractClaimsRequest(BaseModel):
    namespace: str

class ExtractClaimsResponse(BaseModel):
    claims: List[Claim]

class SearchResult(BaseModel):
    title: str
    snippet: str
    url: str
    source_domain: str
    credibility_score: float = 0.5

class FactCheckResult(BaseModel):
    claim: Claim
    verdict: str  # "TRUE", "FALSE", "UNCERTAIN"
    confidence: float
    explanation: str
    sources: List[SearchResult]
    evidence_summary: str

class SearchClaimRequest(BaseModel):
    claim: Claim

class SearchClaimResponse(BaseModel):
    result: FactCheckResult

class HealthResponse(BaseModel):
    status: str
    groq_api: bool = False
    qdrant_db: bool = False
    gemini_api: bool = False
    pinecone_api: bool = False
    google_search_api: bool = False

from fastapi import APIRouter, HTTPException
from backend.app.core.logging import logger
from backend.app.models.schemas import (
    ExtractClaimsRequest, ExtractClaimsResponse,
    SearchClaimRequest, SearchClaimResponse
)
from backend.app.services.claim_service import extract_claims_for_namespace
from backend.app.services.search_service import fact_check_single_claim

router = APIRouter()

@router.post("/claims/extract", response_model=ExtractClaimsResponse)
def extract_claims(payload: ExtractClaimsRequest):
    """
    Extract verifiable factual claims from transcript document chunks of a processed video namespace.
    """
    logger.info(f"Extracting factual claims for namespace '{payload.namespace}'...")
    claims = extract_claims_for_namespace(payload.namespace)
    logger.info(f"Extracted {len(claims)} claims for namespace '{payload.namespace}'.")
    return ExtractClaimsResponse(claims=claims)

@router.post("/claims/search", response_model=SearchClaimResponse)
def search_claim(payload: SearchClaimRequest):
    """
    Search web evidence for a single claim and return AI fact-check analysis with credibility ratings.
    """
    logger.info(f"Fact-checking claim: '{payload.claim.text}'")
    result = fact_check_single_claim(payload.claim)
    logger.info(f"Fact check completed for claim '{payload.claim.text}': Verdict = {result.verdict} (Confidence: {result.confidence:.2f})")
    return SearchClaimResponse(result=result)

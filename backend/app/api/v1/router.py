from fastapi import APIRouter
from backend.app.api.v1.endpoints import process, qa, claims, health

api_router = APIRouter()

api_router.include_router(health.router, tags=["Health"])
api_router.include_router(process.router, tags=["Video Processing"])
api_router.include_router(qa.router, tags=["Q&A Chat"])
api_router.include_router(claims.router, tags=["Fact Checking & Claims"])

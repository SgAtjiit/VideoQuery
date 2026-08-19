from fastapi import APIRouter, HTTPException
from backend.app.core.logging import logger
from backend.app.models.schemas import ProcessVideoRequest, ProcessVideoResponse
from backend.app.services.youtube_service import extract_video_id, get_video_title, get_youtube_transcript
from backend.app.services.rag_service import polish_transcript_with_gemini, split_text_into_documents, create_and_store_embeddings

router = APIRouter()

@router.post("/process", response_model=ProcessVideoResponse)
def process_video(payload: ProcessVideoRequest):
    """
    Process YouTube video:
    1. Extract video ID and metadata title
    2. Fetch transcript
    3. Polish transcript with Groq LLM
    4. Split into document chunks
    5. Generate vector embeddings and store in Qdrant DB
    """
    logger.info(f"Processing YouTube video URL: {payload.url}")
    video_id = extract_video_id(payload.url)
    if not video_id:
        logger.error(f"Failed to extract video ID from URL: {payload.url}")
        raise HTTPException(status_code=400, detail="Invalid YouTube URL provided.")

    logger.info(f"Extracted video ID: {video_id}")
    video_title = get_video_title(video_id)
    logger.info(f"Fetched video title: '{video_title}'")
    
    raw_transcript = get_youtube_transcript(video_id)
    if not raw_transcript:
        logger.error(f"Failed to fetch transcript for video ID: {video_id}")
        raise HTTPException(status_code=400, detail="Failed to fetch transcript for this video. Captions may be disabled.")

    logger.info(f"Fetched raw transcript length: {len(raw_transcript)} chars. Polishing transcript...")
    polished_transcript = polish_transcript_with_gemini(raw_transcript, video_title)
    
    logger.info("Splitting transcript text into document chunks...")
    docs = split_text_into_documents(polished_transcript, video_title)
    if not docs:
        logger.error("Failed to split transcript text into document chunks.")
        raise HTTPException(status_code=500, detail="Failed to split transcript into document chunks.")

    logger.info(f"Generated {len(docs)} document chunks. Storing in Qdrant vector database...")
    vector_store, namespace = create_and_store_embeddings(docs, video_title)
    if not vector_store or not namespace:
        logger.error("Failed to store embeddings in Qdrant vector database.")
        raise HTTPException(status_code=500, detail="Failed to create and store embeddings in Qdrant vector database.")

    logger.info(f"Successfully processed video '{video_title}' into namespace '{namespace}' ({len(docs)} chunks indexed)")
    return ProcessVideoResponse(
        success=True,
        video_id=video_id,
        video_title=video_title,
        namespace=namespace,
        chunks_count=len(docs),
        message="Video processed and indexed successfully.",
        raw_transcript=raw_transcript,
        polished_transcript=polished_transcript
    )

import re
import requests
from typing import Optional
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled
from backend.app.core.logging import logger

def extract_video_id(url: str) -> Optional[str]:
    """Extract YouTube video ID from various URL formats."""
    patterns = [
        r'(?:youtube\.com\/watch\?v=|youtu\.be\/|youtube\.com\/embed\/|youtube\.com\/v\/|youtube\.com\/e\/|youtube\.com\/user\/.+\/|youtube\.com\/user\/(?!.+\/)|youtube\.com\/.*[?&]v=|youtube\.com\/.*[?&]vi=)([^#&?\/\s]{11})',
        r'(?:youtube\.com\/shorts\/|youtube\.com\/live\/)([^#&?\/\s]{11})'
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None

def get_video_title(video_id: str) -> str:
    """Fetch video title from YouTube HTML metadata."""
    try:
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        response = requests.get(f"https://www.youtube.com/watch?v={video_id}", headers=headers, timeout=10)
        if response.status_code == 200:
            match = re.search(r'<title>(.+?) - YouTube</title>', response.text)
            if match:
                return match.group(1)
        return f"YouTube Video {video_id}"
    except Exception as e:
        logger.warning(f"Could not get video title: {str(e)}")
        return f"YouTube Video {video_id}"

def get_youtube_transcript(video_id: str) -> Optional[str]:
    """Extract transcript text for a YouTube video ID."""
    transcript_list = None
    
    # 1. Try YouTubeTranscriptApi instance fetch
    try:
        api = YouTubeTranscriptApi()
        if hasattr(api, 'fetch'):
            transcript_list = api.fetch(video_id)
        elif hasattr(YouTubeTranscriptApi, 'get_transcript'):
            transcript_list = YouTubeTranscriptApi.get_transcript(video_id)
    except Exception as e:
        logger.warning(f"Primary transcript fetch failed for video {video_id}: {str(e)}")

    # 2. Fallback static call if instance fetch was not available
    if not transcript_list:
        try:
            if hasattr(YouTubeTranscriptApi, 'get_transcript'):
                transcript_list = YouTubeTranscriptApi.get_transcript(video_id)
        except Exception as e:
            logger.warning(f"Static transcript fetch failed for video {video_id}: {str(e)}")

    if not transcript_list:
        logger.error(f"No transcript content could be fetched for video {video_id}")
        return None

    parts = []
    for part in transcript_list:
        if hasattr(part, 'text'):
            parts.append(part.text)
        elif isinstance(part, dict) and 'text' in part:
            parts.append(part['text'])
        else:
            parts.append(str(part))
            
    full_transcript = " ".join(parts).strip()
    if not full_transcript:
        logger.error(f"Transcript text is empty for video {video_id}")
        return None

    logger.info(f"Successfully fetched transcript for video {video_id} ({len(full_transcript)} characters)")
    return full_transcript

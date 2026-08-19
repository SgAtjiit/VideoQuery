import os
import time
from typing import List, Dict, Any, Tuple, Optional
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http import models

from backend.app.core.config import settings
from backend.app.core.logging import logger
from backend.app.models.schemas import ChatMessage, SourceDoc

# In-memory document chunk store keyed by namespace for fast claim extraction
_DOCUMENT_CACHE: Dict[str, List[Document]] = {}

_EMBEDDINGS_MODEL = None
_LLM_MODEL = None
_QDRANT_CLIENT: Optional[QdrantClient] = None

def get_embeddings_model():
    global _EMBEDDINGS_MODEL
    if _EMBEDDINGS_MODEL is None:
        try:
            os.environ["TOKENIZERS_PARALLELISM"] = "false"
            _EMBEDDINGS_MODEL = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                cache_folder=None
            )
        except Exception as e:
            logger.error(f"Failed to initialize embeddings model: {str(e)}")
            return None
    return _EMBEDDINGS_MODEL

def get_llm():
    global _LLM_MODEL
    if _LLM_MODEL is not None:
        return _LLM_MODEL

    # Primary LLM: Groq
    groq_key = settings.GROQ_API_KEY
    if groq_key and groq_key.strip():
        try:
            model_name = settings.GROQ_MODEL or "llama-3.3-70b-versatile"
            _LLM_MODEL = ChatGroq(
                groq_api_key=groq_key,
                model_name=model_name,
                temperature=0.2,
                max_tokens=2048
            )
            logger.info(f"Initialized Groq LLM model: {model_name}")
            return _LLM_MODEL
        except Exception as e:
            logger.error(f"Failed to initialize Groq LLM: {str(e)}")

    # Fallback LLM: Google Gemini
    gemini_key = settings.GOOGLE_API_KEY
    if gemini_key and gemini_key.strip():
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            _LLM_MODEL = ChatGoogleGenerativeAI(
                model="gemini-1.5-flash",
                google_api_key=gemini_key,
                temperature=0.2,
                max_output_tokens=2048
            )
            logger.info("Initialized Google Gemini LLM fallback")
            return _LLM_MODEL
        except Exception as e:
            logger.error(f"Failed to initialize Gemini fallback: {str(e)}")

    logger.error("No valid LLM API key configured (GROQ_API_KEY or GOOGLE_API_KEY)!")
    return None

def get_qdrant_client() -> Optional[QdrantClient]:
    global _QDRANT_CLIENT
    if _QDRANT_CLIENT is not None:
        return _QDRANT_CLIENT

    qdrant_url = settings.QDRANT_URL or "http://localhost:6333"
    try:
        client = QdrantClient(url=qdrant_url, timeout=5)
        client.get_collections()
        _QDRANT_CLIENT = client
        logger.info(f"Successfully connected to Qdrant server at {qdrant_url}")
        return _QDRANT_CLIENT
    except Exception as e:
        logger.warning(f"Could not connect to Qdrant server at {qdrant_url}: {str(e)}. Initializing in-memory Qdrant client fallback.")
        try:
            _QDRANT_CLIENT = QdrantClient(location=":memory:")
            return _QDRANT_CLIENT
        except Exception as e2:
            logger.error(f"Failed to initialize in-memory Qdrant fallback: {str(e2)}")
            return None

def polish_transcript_with_gemini(raw_transcript: str, video_title: str) -> str:
    """Polish raw YouTube transcript using LLM to make it context-aware and AI-friendly."""
    llm = get_llm()
    if not llm:
        logger.warning("LLM not available for transcript polishing, returning raw transcript")
        return raw_transcript

    polishing_prompt = """
You are an expert transcript editor. Your task is to transform a raw YouTube transcript into a well-structured, context-aware document that preserves ALL original meaning while making it readable and AI-friendly.

VIDEO TITLE: {video_title}

INSTRUCTIONS:
🔤 1. Structure the Text into Complete Paragraphs
- Each paragraph should focus on a single idea or topic
- Avoid mixing unrelated points in the same paragraph  
- Ensure each paragraph is self-contained and doesn't rely on previous ones to be understood

🔍 2. Clarify Ambiguity
- Replace vague references like "this," "it," "they," "that thing" with the actual subject or entity
- Use the video title and context to identify what specific products, people, or concepts are being discussed

✍️ 3. Correct Language Issues
- Fix grammar, punctuation, and spelling
- Remove filler words like "um," "uh," "you know," "like," etc.

🧠 4. Preserve All Meaning
- Do NOT summarize or shorten the transcript
- Keep all opinions, data, references, comparisons, and examples intact

RAW TRANSCRIPT:
{raw_transcript}

POLISHED TRANSCRIPT:
"""
    try:
        max_chunk_size = 8000
        if len(raw_transcript) <= max_chunk_size:
            prompt = polishing_prompt.format(video_title=video_title, raw_transcript=raw_transcript)
            response = llm.invoke(prompt)
            polished = str(response.content).strip()
            return polished if polished and len(polished) > 100 else raw_transcript
        else:
            chunks = []
            words = raw_transcript.split()
            current_chunk = []
            current_size = 0
            for word in words:
                current_chunk.append(word)
                current_size += len(word) + 1
                if current_size >= max_chunk_size:
                    chunks.append(" ".join(current_chunk))
                    current_chunk = []
                    current_size = 0
            if current_chunk:
                chunks.append(" ".join(current_chunk))

            polished_chunks = []
            for chunk in chunks:
                chunk_prompt = polishing_prompt.format(video_title=video_title, raw_transcript=chunk)
                try:
                    response = llm.invoke(chunk_prompt)
                    p_chunk = str(response.content).strip()
                    polished_chunks.append(p_chunk if p_chunk and len(p_chunk) > 50 else chunk)
                except Exception as e:
                    logger.warning(f"Error polishing transcript chunk: {str(e)}")
                    polished_chunks.append(chunk)
                time.sleep(0.2)
            return "\n\n".join(polished_chunks)
    except Exception as e:
        logger.error(f"Error polishing transcript: {str(e)}")
        return raw_transcript

def split_text_into_documents(text: str, video_title: str) -> List[Document]:
    """Split transcript text into LangChain document chunks."""
    try:
        doc = Document(page_content=text, metadata={"source": video_title})
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100,
            length_function=len,
        )
        docs = text_splitter.split_documents([doc])
        for i, chunk in enumerate(docs):
            chunk.metadata["chunk_id"] = i
            chunk.metadata["video_title"] = video_title
        return docs
    except Exception as e:
        logger.error(f"Error splitting text into documents: {str(e)}")
        return []

def create_and_store_embeddings(docs: List[Document], video_title: str) -> Tuple[Optional[QdrantVectorStore], Optional[str]]:
    """Store document chunks into Qdrant vector index under a video namespace metadata payload."""
    try:
        video_namespace = ''.join(e for e in video_title if e.isalnum()).lower()[:40]
        video_namespace = video_namespace.replace(" ", "-")
        if not video_namespace:
            video_namespace = f"video-{int(time.time())}"

        embeddings = get_embeddings_model()
        qdrant_client = get_qdrant_client()

        if embeddings is None or qdrant_client is None:
            logger.error("Embeddings model or Qdrant client not initialized.")
            return None, None

        collection_name = settings.QDRANT_COLLECTION_NAME or "youtube-qa-bot"

        for doc in docs:
            doc.metadata["namespace"] = video_namespace

        # Ensure Qdrant collection exists without raising 409 Conflict
        try:
            collections = [c.name for c in qdrant_client.get_collections().collections]
            if collection_name not in collections:
                logger.info(f"Creating Qdrant collection: {collection_name}")
                qdrant_client.create_collection(
                    collection_name=collection_name,
                    vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE)
                )
        except Exception as e:
            if "already exists" not in str(e).lower() and "409" not in str(e):
                logger.error(f"Error checking/creating Qdrant collection: {str(e)}")

        vector_store = QdrantVectorStore(
            client=qdrant_client,
            collection_name=collection_name,
            embedding=embeddings
        )
        vector_store.add_documents(docs)

        # Cache documents in memory for claim extraction service
        _DOCUMENT_CACHE[video_namespace] = docs
        logger.info(f"Successfully indexed {len(docs)} chunks into Qdrant collection '{collection_name}' (namespace '{video_namespace}')")
        return vector_store, video_namespace
    except Exception as e:
        logger.error(f"Error in create_and_store_embeddings: {str(e)}")
        return None, None

def get_cached_docs(namespace: str) -> List[Document]:
    """Retrieve document chunks cached for a namespace."""
    return _DOCUMENT_CACHE.get(namespace, [])

def process_query(query: str, namespace: str, chat_history: List[ChatMessage]) -> Tuple[str, List[SourceDoc]]:
    """Process a user question against the Qdrant vector store using LCEL Conversational RAG."""
    try:
        embeddings = get_embeddings_model()
        llm = get_llm()
        qdrant_client = get_qdrant_client()
        if not embeddings or not llm or not qdrant_client:
            return "Server models or vector database not properly initialized.", []

        collection_name = settings.QDRANT_COLLECTION_NAME or "youtube-qa-bot"

        # Qdrant payload metadata filter by video namespace
        qdrant_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.namespace",
                    match=models.MatchValue(value=namespace)
                )
            ]
        )

        vector_store = QdrantVectorStore(
            client=qdrant_client,
            collection_name=collection_name,
            embedding=embeddings
        )

        retriever = vector_store.as_retriever(
            search_kwargs={
                "k": 5,
                "filter": qdrant_filter
            }
        )

        source_documents = retriever.invoke(query)

        lc_chat_history = []
        for msg in chat_history:
            if msg.role == "user":
                lc_chat_history.append(HumanMessage(content=msg.content))
            else:
                lc_chat_history.append(AIMessage(content=msg.content))

        context_str = "\n\n".join(
            f"--- Segment {i+1} ---\n{doc.page_content}"
            for i, doc in enumerate(source_documents)
        )

        qa_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are an expert AI assistant providing detailed and accurate answers about YouTube video content.\n"
             "Use ONLY the retrieved video transcript segments below to answer the user's question.\n"
             "If the answer is not contained within the provided context, state politely that the information is not in the transcript.\n\n"
             "RETRIEVED TRANSCRIPT SEGMENTS:\n{context}"),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])

        chain = qa_prompt | llm | StrOutputParser()

        answer = chain.invoke({
            "context": context_str if context_str else "No relevant transcript segments found.",
            "chat_history": lc_chat_history,
            "input": query
        })

        sources = [
            SourceDoc(content=doc.page_content, metadata=doc.metadata)
            for doc in source_documents
        ]

        if not sources and ("I don't know" in answer or "couldn't find" in answer or not answer.strip()):
            answer = "I couldn't find specific information about that in the video transcript. Could you try rephrasing your question?"

        return str(answer), sources
    except Exception as e:
        logger.error(f"Error processing RAG query: {str(e)}")
        return f"Error processing query: {str(e)}", []

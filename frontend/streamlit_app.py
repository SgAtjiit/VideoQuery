import os
import requests
import streamlit as st
from typing import List, Dict, Any

# Page Configuration
st.set_page_config(
    page_title="YouTube Video Q&A Bot with Fact Checker",
    page_icon="🎬",
    layout="wide"
)

# Custom CSS for Modern UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.3rem;
        font-weight: 700;
        background: linear-gradient(90deg, #FF0000 0%, #FF4B4B 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #6c757d;
        margin-bottom: 1.5rem;
    }
    .status-badge {
        display: inline-block;
        padding: 0.25em 0.6em;
        font-size: 85%;
        font-weight: 700;
        border-radius: 10px;
    }
    .badge-true { background-color: #d4edda; color: #155724; }
    .badge-false { background-color: #f8d7da; color: #721c24; }
    .badge-uncertain { background-color: #fff3cd; color: #856404; }
</style>
""", unsafe_allow_html=True)

# Base API Configuration
DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://localhost:8000/api/v1")

if "api_url" not in st.session_state:
    st.session_state.api_url = DEFAULT_API_URL

# Session State Initialization
session_vars = {
    'raw_transcription': None,
    'transcription': None,
    'video_title': None,
    'video_url': None,
    'namespace': None,
    'chat_history': [],
    'extracted_claims': [],
    'fact_check_results': {}
}

for var, default_val in session_vars.items():
    if var not in st.session_state:
        st.session_state[var] = default_val

# Sidebar Configuration & Health Check
with st.sidebar:
    st.header("⚙️ System Status & Settings")
    st.session_state.api_url = st.text_input(
        "FastAPI Backend Endpoint:",
        value=st.session_state.api_url
    )
    
    st.subheader("📡 Backend API Status")
    health_status = None
    try:
        resp = requests.get(f"{st.session_state.api_url}/health", timeout=5)
        if resp.status_code == 200:
            health_status = resp.json()
            st.success(f"✅ Backend Connected ({health_status.get('status', 'OK')})")
            
            # API Badges
            c1, c2 = st.columns(2)
            with c1:
                st.write("Groq LLM:", "✅" if health_status.get('groq_api') else "❌")
                st.write("Qdrant DB:", "✅" if health_status.get('qdrant_db') else "❌")
            with c2:
                st.write("Search API:", "✅" if health_status.get('google_search_api') else "❌")
        else:
            st.error(f"❌ Backend error: Status {resp.status_code}")
    except Exception as e:
        st.error("❌ Cannot reach FastAPI Backend")
        st.caption("Ensure the backend server is running via `uvicorn backend.app.main:app --reload`")

    st.markdown("---")
    with st.expander("❓ Help & Architecture"):
        st.markdown("""
        **Architecture Stack**:
        - **Backend**: FastAPI REST Endpoints (`/process`, `/qa`, `/claims`)
        - **RAG Engine**: LangChain + Qdrant Vector Database
        - **LLM**: Groq LLM (llama-3.3-70b-versatile)
        - **Frontend**: Streamlit
        """)

# Header
st.markdown('<div class="main-header">🎬 YouTube Video Q&A Bot with Fact Checker</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Industry-standard RAG microservices platform for extracting insights and verifying claims from YouTube videos.</div>', unsafe_allow_html=True)

# Main Navigation Tabs
tab1, tab2, tab3 = st.tabs(["📺 Video Processing", "💬 Q&A Chat", "🔍 Source Finder & Fact Checker"])

# TAB 1: VIDEO PROCESSING
with tab1:
    st.header("Process YouTube Video")
    youtube_url = st.text_input("Enter YouTube URL:", key="url_input", placeholder="https://www.youtube.com/watch?v=...")
    
    if st.button("🚀 Process Video", type="primary"):
        if not youtube_url:
            st.warning("Please enter a YouTube video URL.")
        else:
            with st.spinner("Processing YouTube transcript, enhancing quality with AI, and indexing into Pinecone..."):
                try:
                    payload = {"url": youtube_url}
                    res = requests.post(f"{st.session_state.api_url}/process", json=payload, timeout=120)
                    
                    if res.status_code == 200:
                        data = res.json()
                        st.session_state.video_title = data.get("video_title")
                        st.session_state.video_url = youtube_url
                        st.session_state.namespace = data.get("namespace")
                        st.session_state.raw_transcription = data.get("raw_transcript")
                        st.session_state.transcription = data.get("polished_transcript")
                        st.session_state.chat_history = []
                        st.session_state.extracted_claims = []
                        st.session_state.fact_check_results = {}
                        
                        st.success(f"🎉 Success! Processed video title: **{st.session_state.video_title}** ({data.get('chunks_count')} chunks indexed)")
                    else:
                        err_msg = res.json().get("detail", "Processing failed.")
                        st.error(f"Error processing video: {err_msg}")
                except Exception as e:
                    st.error(f"Failed to communicate with backend: {str(e)}")

    if st.session_state.transcription and st.session_state.video_title:
        st.markdown("---")
        st.subheader("📹 Processed Video Metadata")
        st.markdown(f"**Title:** {st.session_state.video_title}")
        st.markdown(f"**Pinecone Namespace:** `{st.session_state.namespace}`")
        
        with st.expander("📄 View Polished AI Transcript"):
            st.text_area("Transcript:", st.session_state.transcription, height=350, disabled=True)

# TAB 2: Q&A CHAT
with tab2:
    st.header("💬 Chat with Video Content")
    
    if not st.session_state.namespace:
        st.info("👆 Please process a YouTube video first in the 'Video Processing' tab.")
    else:
        st.markdown(f"**Currently discussing:** *{st.session_state.video_title}*")
        
        # Display existing chat messages
        for msg in st.session_state.chat_history:
            role = msg.get("role")
            content = msg.get("content")
            with st.chat_message(role):
                st.write(content)

        # Input for user question
        user_query = st.chat_input("Ask a question about this video...")
        if user_query:
            # Display user message
            with st.chat_message("user"):
                st.write(user_query)
            
            # Format chat history for backend request
            formatted_history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.chat_history
            ]
            
            with st.chat_message("assistant"):
                with st.spinner("Searching transcript & generating answer..."):
                    try:
                        payload = {
                            "question": user_query,
                            "namespace": st.session_state.namespace,
                            "chat_history": formatted_history
                        }
                        res = requests.post(f"{st.session_state.api_url}/qa", json=payload, timeout=30)
                        
                        if res.status_code == 200:
                            data = res.json()
                            answer = data.get("answer", "")
                            sources = data.get("sources", [])
                            
                            st.write(answer)
                            
                            if sources:
                                with st.expander("📚 Source Segments from Transcript"):
                                    for i, src in enumerate(sources, 1):
                                        st.markdown(f"**Segment {i}:**")
                                        st.markdown(src.get("content", ""))
                                        st.markdown("---")
                                        
                            # Append to session state
                            st.session_state.chat_history.append({"role": "user", "content": user_query})
                            st.session_state.chat_history.append({"role": "assistant", "content": answer})
                        else:
                            st.error(f"Error getting answer: {res.text}")
                    except Exception as e:
                        st.error(f"Backend API error: {str(e)}")

# TAB 3: SOURCE FINDER & FACT CHECKER
with tab3:
    st.header("🔍 Extract & Fact-Check Factual Claims")
    
    if not st.session_state.namespace:
        st.info("👆 Please process a YouTube video first in the 'Video Processing' tab.")
    else:
        st.markdown(f"**Target Video:** *{st.session_state.video_title}*")
        
        if st.button("📝 Extract Verifiable Claims from Transcript"):
            with st.spinner("Analyzing video chunks for verifiable claims..."):
                try:
                    payload = {"namespace": st.session_state.namespace}
                    res = requests.post(f"{st.session_state.api_url}/claims/extract", json=payload, timeout=60)
                    
                    if res.status_code == 200:
                        claims = res.json().get("claims", [])
                        st.session_state.extracted_claims = claims
                        if claims:
                            st.success(f"✅ Extracted {len(claims)} verifiable claims from transcript!")
                        else:
                            st.warning("No distinct verifiable claims were found.")
                    else:
                        st.error("Failed to extract claims.")
                except Exception as e:
                    st.error(f"Error communicating with backend: {str(e)}")
                    
        st.markdown("---")
        
        if st.session_state.extracted_claims:
            st.subheader(f"📋 Claims Identified ({len(st.session_state.extracted_claims)})")
            
            for i, claim_item in enumerate(st.session_state.extracted_claims):
                claim_text = claim_item.get("text", "")
                claim_cat = claim_item.get("category", "general")
                source_chunk = claim_item.get("source_chunk", "")
                
                with st.expander(f"Claim {i+1}: {claim_text[:90]}...", expanded=False):
                    st.markdown(f"**Full Claim:** {claim_text}")
                    st.markdown(f"**Category:** `{claim_cat}`")
                    st.markdown(f"**Original Context Chunk:** *{source_chunk}*")
                    
                    btn_key = f"check_claim_{i}"
                    if st.button(f"🔍 Fact-Check Claim {i+1}", key=btn_key):
                        with st.spinner("Searching web evidence and running AI analysis..."):
                            try:
                                payload = {"claim": claim_item}
                                res = requests.post(f"{st.session_state.api_url}/claims/search", json=payload, timeout=45)
                                
                                if res.status_code == 200:
                                    fact_res = res.json().get("result", {})
                                    st.session_state.fact_check_results[i] = fact_res
                                else:
                                    st.error("Failed to perform fact-check.")
                            except Exception as e:
                                st.error(f"Backend search error: {str(e)}")
                                
                    # Render fact check result if available
                    if i in st.session_state.fact_check_results:
                        res_data = st.session_state.fact_check_results[i]
                        verdict = res_data.get("verdict", "UNCERTAIN")
                        conf = res_data.get("confidence", 0.0)
                        explanation = res_data.get("explanation", "")
                        evidence_sum = res_data.get("evidence_summary", "")
                        sources = res_data.get("sources", [])
                        
                        badge_class = "badge-true" if verdict == "TRUE" else "badge-false" if verdict == "FALSE" else "badge-uncertain"
                        
                        st.markdown("---")
                        st.markdown(f"### Verdict: <span class='status-badge {badge_class}'>{verdict}</span> (Confidence: {conf:.1%})", unsafe_allow_html=True)
                        st.markdown(f"**Analysis:** {explanation}")
                        if evidence_sum:
                            st.markdown(f"**Evidence Summary:** {evidence_sum}")
                            
                        if sources:
                            st.markdown("**Evidence Sources:**")
                            for j, src in enumerate(sources, 1):
                                title = src.get("title", "")
                                url = src.get("url", "")
                                domain = src.get("source_domain", "")
                                cred = src.get("credibility_score", 0.5)
                                snippet = src.get("snippet", "")
                                
                                st.markdown(f"{j}. [{title}]({url}) *(Domain: {domain}, Credibility: {cred:.1%})*")
                                st.markdown(f"   > {snippet}")

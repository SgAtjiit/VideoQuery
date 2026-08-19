import json
import requests
import wikipedia
from urllib.parse import urlparse
from typing import List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.app.core.config import settings
from backend.app.core.logging import logger
from backend.app.models.schemas import Claim, SearchResult, FactCheckResult

CREDIBLE_DOMAINS = {
    # News & Media
    'reuters.com': 0.95, 'ap.org': 0.95, 'bbc.com': 0.90,
    'npr.org': 0.90, 'pbs.org': 0.85, 'wsj.com': 0.85,
    'nytimes.com': 0.85, 'washingtonpost.com': 0.85,
    'theguardian.com': 0.80, 'economist.com': 0.85,
    # Academic & Research
    'edu': 0.95, 'gov': 0.98, 'nature.com': 0.95,
    'science.org': 0.95, 'cell.com': 0.95,
    'pubmed.ncbi.nlm.nih.gov': 0.95, 'nih.gov': 0.95,
    'who.int': 0.95, 'cdc.gov': 0.95,
    # Reference
    'britannica.com': 0.85, 'merriam-webster.com': 0.80,
    'wikipedia.org': 0.70,
    # Tech & Business
    'techcrunch.com': 0.75, 'arstechnica.com': 0.80,
    'wired.com': 0.75, 'forbes.com': 0.75,
    'bloomberg.com': 0.85, 'cnbc.com': 0.75,
    # Fact-checking sites
    'snopes.com': 0.90, 'factcheck.org': 0.95,
    'politifact.com': 0.90, 'fullfact.org': 0.90
}

def extract_domain(url: str) -> str:
    """Extract domain from URL."""
    try:
        domain = urlparse(url).netloc.lower()
        if domain.startswith('www.'):
            domain = domain[4:]
        return domain
    except Exception:
        return ""

def search_with_serpapi(query: str, max_results: int = 8) -> List[SearchResult]:
    """Search web via SerpAPI."""
    results = []
    if not settings.SERPAPI_KEY:
        return results
    try:
        params = {
            "q": query,
            "api_key": settings.SERPAPI_KEY,
            "engine": "google",
            "num": str(min(max_results, 10)),
            "gl": "us",
            "hl": "en",
            "safe": "active",
            "filter": "1"
        }
        response = requests.get("https://serpapi.com/search", params=params, timeout=10)
        if response.status_code == 200:
            data = response.json()
            for item in data.get("organic_results", []):
                title = item.get("title", "")
                snippet = item.get("snippet", "")
                link = item.get("link", "")
                if title and snippet and link:
                    domain = extract_domain(link)
                    base = CREDIBLE_DOMAINS.get(domain, 0.6)
                    results.append(SearchResult(
                        title=title, snippet=snippet, url=link,
                        source_domain=domain, credibility_score=min(1.0, base + 0.1)
                    ))
    except Exception as e:
        logger.error(f"SerpAPI search error: {str(e)}")
    return results

def search_with_google_custom(query: str, max_results: int = 5) -> List[SearchResult]:
    """Search web using Google Custom Search API."""
    results = []
    if not settings.GOOGLE_SEARCH_API_KEY or not settings.GOOGLE_SEARCH_ENGINE_ID:
        return results
    try:
        params = {
            'key': settings.GOOGLE_SEARCH_API_KEY,
            'cx': settings.GOOGLE_SEARCH_ENGINE_ID,
            'q': query,
            'num': min(max_results, 10),
            'safe': 'active'
        }
        response = requests.get('https://www.googleapis.com/customsearch/v1', params=params, timeout=10)
        if response.status_code == 200:
            data = response.json()
            for item in data.get('items', []):
                title = item.get('title', '')
                snippet = item.get('snippet', '')
                link = item.get('link', '')
                if title and snippet and link:
                    domain = extract_domain(link)
                    results.append(SearchResult(
                        title=title, snippet=snippet, url=link,
                        source_domain=domain, credibility_score=CREDIBLE_DOMAINS.get(domain, 0.5)
                    ))
    except Exception as e:
        logger.error(f"Google Custom Search error: {str(e)}")
    return results

def search_wikipedia_evidence(query: str, max_results: int = 3) -> List[SearchResult]:
    """Search Wikipedia for evidence."""
    results = []
    try:
        wikipedia.set_lang("en")
        search_results = wikipedia.search(query, results=max_results * 2)
        for title in search_results[:max_results]:
            try:
                page = wikipedia.page(title, auto_suggest=False)
                results.append(SearchResult(
                    title=page.title, snippet=page.summary[:500], url=page.url,
                    source_domain="wikipedia.org", credibility_score=0.85
                ))
            except Exception:
                continue
    except Exception as e:
        logger.error(f"Wikipedia search error: {str(e)}")
    return results

def search_claim_evidence(claim_text: str, max_results: int = 8) -> List[SearchResult]:
    """Retrieve evidence sources for a claim using SerpAPI -> Google Custom Search -> Wikipedia."""
    all_results = []
    serp_results = search_with_serpapi(claim_text, max_results=max_results)
    if serp_results:
        all_results.extend(serp_results)
    else:
        google_results = search_with_google_custom(claim_text, max_results=max_results // 2)
        if google_results:
            all_results.extend(google_results)

    if len(all_results) < 3:
        wiki_results = search_wikipedia_evidence(claim_text, max_results=3)
        all_results.extend(wiki_results)

    unique_results = []
    seen_urls = set()
    for res in all_results:
        if res.url not in seen_urls:
            unique_results.append(res)
            seen_urls.add(res.url)

    unique_results.sort(key=lambda x: x.credibility_score, reverse=True)
    return unique_results[:max_results]

def calculate_evidence_similarity(claim_text: str, evidence: List[SearchResult]) -> List[float]:
    """Calculate similarity scores using TF-IDF."""
    if not evidence:
        return []
    try:
        texts = [claim_text] + [res.snippet for res in evidence]
        vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
        tfidf_matrix = vectorizer.fit_transform(texts)
        claim_vec = tfidf_matrix[0]
        evidence_vecs = tfidf_matrix[1:]
        similarities = cosine_similarity(claim_vec, evidence_vecs)[0]
        return similarities.tolist()
    except Exception:
        return [0.0] * len(evidence)

def basic_semantic_analysis(claim: Claim, evidence: List[SearchResult]) -> FactCheckResult:
    """Fallback keyword overlap analysis when LLM is unavailable."""
    if not evidence:
        return FactCheckResult(
            claim=claim, verdict="UNCERTAIN", confidence=0.0,
            explanation="No evidence found for verification", sources=[],
            evidence_summary="No sources available"
        )
    claim_words = set(claim.text.lower().split())
    total_credibility = 0
    matching_evidence = 0
    for res in evidence:
        evidence_words = set(res.snippet.lower().split())
        if len(claim_words.intersection(evidence_words)) > 2:
            matching_evidence += 1
            total_credibility += res.credibility_score

    if matching_evidence > 0:
        avg_cred = total_credibility / matching_evidence
        confidence = min(0.8, avg_cred * (matching_evidence / len(evidence)))
        verdict = "TRUE" if confidence > 0.5 else "UNCERTAIN"
    else:
        verdict = "UNCERTAIN"
        confidence = 0.2

    return FactCheckResult(
        claim=claim, verdict=verdict, confidence=confidence,
        explanation=f"Based on keyword matching with {matching_evidence} relevant sources",
        sources=evidence, evidence_summary=f"Found {len(evidence)} sources"
    )

def fact_check_single_claim(claim: Claim) -> FactCheckResult:
    """Run full evidence search and analysis for a given claim."""
    from backend.app.services.rag_service import get_llm

    evidence = search_claim_evidence(claim.text)
    if not evidence:
        return FactCheckResult(
            claim=claim, verdict="UNCERTAIN", confidence=0.0,
            explanation="No web evidence found for claim verification.", sources=[],
            evidence_summary="No sources available"
        )

    llm = get_llm()
    if not llm:
        return basic_semantic_analysis(claim, evidence)

    try:
        similarities = calculate_evidence_similarity(claim.text, evidence)
        scored_evidence = []
        for i, res in enumerate(evidence):
            sim = similarities[i] if i < len(similarities) else 0.0
            if res.source_domain == "wikipedia.org":
                c_score = (sim * 0.3) + (res.credibility_score * 0.2)
            else:
                c_score = (sim * 0.4) + (res.credibility_score * 0.8)
                if res.credibility_score > 0.85:
                    c_score *= 1.2
            scored_evidence.append((res, c_score))

        scored_evidence.sort(key=lambda x: x[1], reverse=True)
        top_evidence = [e[0] for e in scored_evidence[:5]]

        analysis_prompt = f"""
Analyze this claim against the provided evidence with extreme attention to detail.

CLAIM TO VERIFY: {claim.text}
CLAIM CATEGORY: {claim.category}

EVIDENCE SOURCES:
{chr(10).join(f'SOURCE {i+1} - {s.source_domain.upper()} (Credibility: {s.credibility_score:.1%}):\nTitle: {s.title}\nContent: {s.snippet}\nURL: {s.url}\n' for i, s in enumerate(top_evidence))}

VERDICT CRITERIA:
- "TRUE": Claim is directly supported by multiple high-credibility sources
- "FALSE": Claim is directly contradicted by credible sources  
- "UNCERTAIN": Insufficient evidence, conflicting information, or only Wikipedia sources

Provide your analysis in JSON format:
{{
    "VERDICT": "TRUE/FALSE/UNCERTAIN",
    "CONFIDENCE": <float between 0.0 and 1.0>,
    "EXPLANATION": "Detailed reasoning focusing on source quality and evidence strength",
    "EVIDENCE_SUMMARY": "Summary of key supporting/contradicting evidence"
}}
"""
        response = llm.invoke(analysis_prompt)
        resp_text = str(response.content).strip()
        if resp_text.startswith('```json'):
            resp_text = resp_text[7:-3]
        elif resp_text.startswith('```'):
            resp_text = resp_text[3:-3]
        resp_text = resp_text.strip()

        parsed = json.loads(resp_text)
        verdict = parsed.get('VERDICT', 'UNCERTAIN').upper()
        if verdict not in ['TRUE', 'FALSE', 'UNCERTAIN']:
            verdict = 'UNCERTAIN'

        confidence = max(0.0, min(1.0, float(parsed.get('CONFIDENCE', 0.5))))
        return FactCheckResult(
            claim=claim, verdict=verdict, confidence=confidence,
            explanation=parsed.get('EXPLANATION', 'No explanation provided.'),
            sources=top_evidence, evidence_summary=parsed.get('EVIDENCE_SUMMARY', '')
        )
    except Exception as e:
        logger.error(f"Error analyzing claim: {str(e)}")
        return basic_semantic_analysis(claim, evidence)

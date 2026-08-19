import json
from typing import List
from langchain_core.documents import Document

from backend.app.core.logging import logger
from backend.app.models.schemas import Claim
from backend.app.services.rag_service import get_llm, get_cached_docs

def extract_claims_from_docs(chunks: List[Document]) -> List[Claim]:
    """Extract factual claims from transcript document chunks using Gemini."""
    llm = get_llm()
    if not llm or not chunks:
        return []

    claims: List[Claim] = []
    claim_extraction_prompt = """
Analyze the following transcript chunk and extract ONLY specific, factual claims that can be independently verified.

🟢 INCLUDE verifiable claims:
- Numbers, statistics, financial data, performance metrics
- Technical specifications, product features, scientific facts
- Historical facts, dates, geopolitical statements, named entity facts

🔴 EXCLUDE:
- Subjective opinions, recommendations, generalized praise/criticism
- Vague references ("it works well"), questions, predictions

Output Format: JSON array of claim objects:
[
  {{"claim": "complete standalone claim text", "category": "category_name"}}
]

If no valid claims exist, return `[]`.

Transcript chunk:
{chunk_content}
"""

    for chunk in chunks:
        try:
            prompt = claim_extraction_prompt.format(chunk_content=chunk.page_content)
            response = llm.invoke(prompt)
            resp_text = str(response.content).strip()
            if resp_text.startswith('```json'):
                resp_text = resp_text[7:-3]
            elif resp_text.startswith('```'):
                resp_text = resp_text[3:-3]
            resp_text = resp_text.strip()

            claims_data = json.loads(resp_text)
            if isinstance(claims_data, list):
                for item in claims_data:
                    if isinstance(item, dict) and 'claim' in item:
                        claims.append(Claim(
                            text=item['claim'],
                            source_chunk=chunk.page_content,
                            category=item.get('category', 'general')
                        ))
        except Exception as e:
            logger.warning(f"Error extracting claim from chunk: {str(e)}")
            continue

    return claims

def extract_claims_for_namespace(namespace: str) -> List[Claim]:
    """Retrieve document chunks cached for namespace and extract claims."""
    docs = get_cached_docs(namespace)
    if not docs:
        logger.warning(f"No cached document chunks found for namespace '{namespace}'.")
        return []
    return extract_claims_from_docs(docs)

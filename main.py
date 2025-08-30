from fastapi import FastAPI, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from embeddings_method.similarity import (
    search_chargeback,
    detect_card_network,
    SearchRequest,
    SearchResponse,
    FinalMatch
)
import os
from auth import verify_jwt
from typing import List, Dict, Any
import google.generativeai as genai
import json
from dotenv import load_dotenv
from embeddings_method.load_embeddings_to_Qdrant import load_embeddings_to_qdrant


GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=GOOGLE_API_KEY)

app = FastAPI(
    title="Chargeback API",
    description="API to search chargeback codes using semantic similarity with Auth0 authentication",
    version="1.0.0"
)

# Custom HTTPBearer to accept raw token or Bearer token
class OptionalBearer(HTTPBearer):
    async def __call__(self, request):
        credentials: HTTPAuthorizationCredentials = await super().__call__(request)
        token = credentials.credentials.strip()
        if token.lower().startswith("bearer "):
            token = token.split(" ", 1)[1]
        return credentials.__class__(scheme="Bearer", credentials=token)

security = OptionalBearer()

@app.on_event("startup")
async def startup_event():
    load_embeddings_to_qdrant()

with open("./embeddings_method/dispute_evidence.json", "r", encoding="utf-8") as f:
    EVIDENCE_DB = json.load(f)

def get_evidence_for_code(network: str, code: str):
    for entry in EVIDENCE_DB:
        if entry["network"].lower() == network.lower() and entry["code"] == code:
            return [{"category": "Evidence", "items": entry["evidence"]}]
    return []

@app.post("/search", response_model=SearchResponse, tags=["Chargeback Search"])
def search(req: SearchRequest, token: dict = Security(verify_jwt)):

    network = detect_card_network(req.card_number,use_llm=req.use_llm)
    top_k = 10
    matches = search_chargeback(req.query, network, top_k)

    prompt = f"""
You are a chargeback dispute assistant.
You will receive:
1. A customer dispute query.
2. A list of dispute reason code matches with scores, categories, and descriptions.
Your task:
- From the given dispute code matches, select exactly one single most relevant dispute code match for the user query.
- Provide a detailed list of evidence items to request from the customer to support this dispute.
- Group the evidence by categories like Identity Verification, Proof of Cancellation, Proof of Charge, Communication Records.
- Return a JSON object with exactly two fields:
  1. "final_match": The selected dispute code match with fields code, category, code_description, and score.
  2. "evidence_suggestions": An array of evidence categories, each with a list of requested evidence items.
Customer Query:
{json.dumps({"card_number": req.card_number, "query": req.query}, indent=2)}
Dispute Code Matches:
{json.dumps([m.dict() if hasattr(m, "dict") else m for m in matches], indent=2)}
Return only the JSON object, nothing else.

Example:

{{
  "final_match": {{
    "score": 0.8334,
    "network": "Discover",
    "category": "Product unacceptable",
    "code": "Faulty goods",
    "code_description": "Product unacceptable"
  }},
  "evidence_suggestions": [
    {{
      "category": "Proof of purchase",
      "items": ["Receipt", "Bank statement"]
    }},
    {{
      "category": "Communication Records",
      "items": ["Email correspondence", "Phone call logs"]
    }}
  ]
}}
"""
    model = genai.GenerativeModel("gemini-1.5-flash")
    response = model.generate_content(prompt)
    response_text = response.text.strip()

    # Strip markdown code block if present
    if response_text.startswith("```json"):
        response_text = response_text.lstrip("`json").strip()
    if response_text.endswith("```"):
        response_text = response_text[:-3].strip()

    print("Sanitized LLM response:", response_text)

    try:
        llm_result = json.loads(response_text)
        final_match_data = llm_result.get("final_match") or (matches[0] if matches else None)
        final_match = FinalMatch(**final_match_data) if final_match_data else None

    except json.JSONDecodeError:
        final_match = FinalMatch(**matches[0]) if matches else None

    # ---- Replace LLM evidence with file-based evidence ----
    evidence_suggestions = []
    if final_match:
        evidence_suggestions = get_evidence_for_code(final_match.network, final_match.code)

    return SearchResponse(
        network=network,
        final_match=final_match,
        evidence_suggestions=evidence_suggestions
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=12000, reload=True)

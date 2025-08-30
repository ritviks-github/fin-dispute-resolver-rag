import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from pydantic import BaseModel
from pii_removal.remove_PII_gemini import remove_pii_and_rewrite
from typing import List, Dict, Any, Union
import google.generativeai as genai
from dotenv import load_dotenv

client = QdrantClient(url="http://34.42.158.73:6333")
collection_name = "chargeback_embeddings"
model = SentenceTransformer("intfloat/e5-small-v2")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=GOOGLE_API_KEY)



#  Models 
class SearchRequest(BaseModel):
    card_number: str
    query: str  
    use_llm: bool = False

class FinalMatch(BaseModel):
    score: float
    network: str
    category: str
    code: str
    code_description: str

class SearchResponse(BaseModel):
    network: str
    final_match: FinalMatch | None
    evidence_suggestions: List[Dict[str, Any]]
    # all_matches: List[Dict[str, Any]]  # add this to hold all matches


def detect_card_network(card_number: str, use_llm: bool = False) -> str:
    """
    Detect the card network using BIN/IIN logic or LLM (Gemini 1.5 Flash) based detection.

    Args:
        card_number (str): The card number to check.
        use_llm (bool): If True, will use an LLM for detection instead of standard rules.

    Returns:
        str: The detected card network or UNKNOWN.
    """

    clean_card = card_number.replace(" ", "").replace("-", "")
    lowered = clean_card.lower()

    # If LLM flag is set, skip BIN/IIN logic and query Gemini
    if use_llm:
        print("[Card Detection] Using LLM (Gemini 1.5 Flash) path...")
        return detect_card_network_llm_gemini(clean_card)

    # Wallet or virtual cards detection
    if "klarna" in lowered:
        return "Klarna"
    if "paypal" in lowered:
        return "Paypal"
    if "cash" in lowered or "square" in lowered:
        return "Cash App Pay"

    if not clean_card.isdigit():
        return "Invalid Card Number"

    first_two = int(clean_card[:2])
    first_three = int(clean_card[:3])
    first_four = int(clean_card[:4])
    first_six = int(clean_card[:6])

    # American Express
    if len(clean_card) == 15 and (clean_card.startswith("34") or clean_card.startswith("37")):
        return "American Express"

    # VISA
    if clean_card.startswith("4") and len(clean_card) in [13, 16, 19]:
        return "VISA"

    # MasterCard
    if len(clean_card) == 16 and (
        51 <= first_two <= 55 or 2221 <= first_four <= 2720
    ):
        return "MasterCard"

    # Discover
    if len(clean_card) in [16, 19] and (
        clean_card.startswith("6011")
        or 622126 <= first_six <= 622925
        or 644 <= first_three <= 649
        or clean_card.startswith("65")
    ):
        return "Discover"

    return "UNKNOWN"


def detect_card_network_llm_gemini(card_number: str) -> str:
    """
    Uses Google Gemini 1.5 Flash to detect the card network from the card number.
    """
    prompt = f"""
    Identify the payment card network for the following card number: {card_number}.
    Possible networks: VISA, MasterCard, American Express, Discover, Paypal, Klarna, Cash App Pay, UNKNOWN.
    Only return the network name, nothing else.
    """

    try:
        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return f"LLM Error: {e}"



def search_chargeback(query: str, network: str, top_k: int = 10):
    
    clean_query = remove_pii_and_rewrite(query)

    query_vector = model.encode([clean_query], normalize_embeddings=True).tolist()[0]

    results = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=top_k,
        query_filter={
            "must": [
                {"key": "network", "match": {"value": network}}
            ]
        }
    ).points

    if not results:
        return [{"message": "No matches found in Qdrant"}]

    return [
        {
            "score": round(res.score, 4),
            "network": res.payload["network"],
            "category": res.payload["category"],
            "code": res.payload["code"],
            "code_description": res.payload["code_description"]
        }
        for res in results
    ]
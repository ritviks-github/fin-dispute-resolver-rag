import re
import logging
import os
import google.generativeai as genai
from presidio_analyzer import AnalyzerEngine, PatternRecognizer, Pattern
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig
from dotenv import load_dotenv 

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

#  Configure Gemini API
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=GOOGLE_API_KEY)

# 2. Initialize Presidio Engines

analyzer = AnalyzerEngine()
anonymizer = AnonymizerEngine()

#  Add Custom Recognizers

# load PAN pattern from env
pan_regex = os.getenv("PAN_PATTERN_REGEX")
pan_score = float(os.getenv("PAN_PATTERN_SCORE", 0.8))
pan_pattern = Pattern(name="PAN Number", regex=pan_regex, score=pan_score)
pan_recognizer = PatternRecognizer(supported_entity="PAN_NUMBER", patterns=[pan_pattern])
analyzer.registry.add_recognizer(pan_recognizer)

# Load TXN pattern from env
txn_regex = os.getenv("TXN_PATTERN_REGEX")
txn_score = float(os.getenv("TXN_PATTERN_SCORE", 0.5))
txn_pattern = Pattern(name="Transaction ID", regex=txn_regex, score=txn_score)
txn_recognizer = PatternRecognizer(supported_entity="TRANSACTION_ID", patterns=[txn_pattern])
analyzer.registry.add_recognizer(txn_recognizer)

# 4. Presidio PII Removal

# types of PII recognized by presedio

# Names (PERSON)
# Email addresses (EMAIL_ADDRESS)
# Phone numbers (PHONE_NUMBER)
# Credit card numbers (CREDIT_CARD)
# IP addresses (IP_ADDRESS)
# US Social Security numbers (US_SSN)
# Dates (DATE_TIME)
# Locations (LOCATION)
# IBAN numbers (IBAN_CODE)
# transaction IDs (custom)
# PAN number (custom)


def remove_pii_with_presidio(text: str) -> str:
    
    results = analyzer.analyze(text=text, language="en", return_decision_process=False)

    anonymized_result = anonymizer.anonymize(
        text=text,
        analyzer_results=results,
        operators={"DEFAULT": OperatorConfig("replace", {"new_value": ""})} 
    )

    return anonymized_result.text.strip()


#  Combine Presidio + Gemini (with Logs)

def remove_pii_and_rewrite(query: str) -> str:
    logger.info("=== PII Cleaning Log ===")
    logger.info(f"Original Query : {query}")

    #  Presidio PII Removal
    try:
        cleaned_query = remove_pii_with_presidio(query)
        logger.info(f"Presidio Cleaned Query : {cleaned_query}")
    except Exception as e:
        logger.error(f"Presidio error: {e}")
        return query  # Fallback to raw query

    prompt = f"{os.getenv('PII_REWRITE_PROMPT')}\nInput Query: \"{cleaned_query}\"\nOutput Query:"


    try:
        response = genai.GenerativeModel("gemini-1.5-flash").generate_content(prompt)
        sanitized_text = response.text.strip() if response.text else ""
        final_query = sanitized_text if sanitized_text else cleaned_query
        logger.info(f"Gemini Rewritten Query : {final_query}")
        return final_query
    except Exception as e:
        logger.error(f"Gemini rewrite failed: {e}")
        return cleaned_query  # Fallback

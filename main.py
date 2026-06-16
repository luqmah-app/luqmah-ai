import os
import json
from fastapi import FastAPI
from anthropic import Anthropic
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

app = FastAPI()

class AnalysisRequest(BaseModel):
    ingredients: str

class EmailDraftRequest(BaseModel):
    product_name: str
    company: str
    flagged_ingredients: list[str]

class EmailReplyRequest(BaseModel):
    email_body: str
    product_name: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/analyze")
def analyze_ingredients(request: AnalysisRequest):
    message = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": f"""You are a halal food expert. Analyze these ingredients and determine if the product is halal, haram, or doubtful.

Ingredients: {request.ingredients}

Respond in this exact JSON format:
{{
    "verdict": "HALAL" or "HARAM" or "DOUBTFUL",
    "reason": "brief explanation",
    "flagged_ingredients": ["list", "of", "concerning", "ingredients"]
}}

Only respond with the JSON, nothing else."""
            }
        ]
    )
    
    text = message.content[0].text.strip()
    if text.startswith("```json"):
        text = text[7:]
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()
    result = json.loads(text)
    return result

@app.post("/draft-email")
def draft_manufacturer_email(request: EmailDraftRequest):
    message = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": f"""You are writing a professional email to a food manufacturer asking about the halal status of their ingredients.

Product: {request.product_name}
Company: {request.company}
Flagged ingredients that need clarification: {', '.join(request.flagged_ingredients)}

Write a polite, professional email asking the manufacturer to clarify the source and processing of the flagged ingredients. The email should explain we are a halal food verification service.

Respond with only the email body, no subject line."""
            }
        ]
    )
    
    return {"email_body": message.content[0].text}

@app.post("/parse-reply")
def parse_manufacturer_reply(request: EmailReplyRequest):
    message = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=512,
        messages=[
            {
                "role": "user",
                "content": f"""You are analyzing a manufacturer's email reply regarding the halal status of their product.

Product: {request.product_name}
Manufacturer's reply: {request.email_body}

Based on the reply, determine the halal verdict.

Respond in this exact JSON format:
{{
    "verdict": "HALAL" or "HARAM" or "DOUBTFUL",
    "reason": "brief explanation of why based on their reply"
}}

Only respond with the JSON, nothing else."""
            }
        ]
    )

    text = message.content[0].text.strip()
    if text.startswith("```json"):
        text = text[7:]
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()
    result = json.loads(text)
    return result
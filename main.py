import os
import json
from fastapi import FastAPI, Request
from anthropic import Anthropic
from dotenv import load_dotenv
from pydantic import BaseModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

load_dotenv()

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

limiter = Limiter(key_func=get_remote_address)
app = FastAPI()
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

class AnalysisRequest(BaseModel):
    ingredients: str

class EmailReplyRequest(BaseModel):
    email_body: str
    product_name: str

@app.api_route("/health", methods=["GET", "HEAD"])
def health():
    return {"status": "ok"}

@app.post("/analyze")
@limiter.limit("30/minute")
def analyze_ingredients(request: Request, body: AnalysisRequest):
    message = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": f"""You are a halal food expert. Analyze these ingredients and determine if the product is halal, haram, or doubtful.

Ingredients: {body.ingredients}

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

@app.post("/parse-reply")
@limiter.limit("10/minute")
def parse_manufacturer_reply(request: Request, body: EmailReplyRequest):
    message = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=512,
        messages=[
            {
                "role": "user",
                "content": f"""You are analyzing a manufacturer's email reply regarding the halal status of their product.

Product: {body.product_name}
Manufacturer's reply: {body.email_body}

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
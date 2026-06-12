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
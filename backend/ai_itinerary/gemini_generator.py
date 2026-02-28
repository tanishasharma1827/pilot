import os
import json
import google.generativeai as genai
from dotenv import load_dotenv

from .prompt_builder import build_itinerary_prompt

load_dotenv()

class GeminiItineraryGenerator:

    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in .env")

        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel("gemini-1.0-pro")

    def generate_itinerary(
        self,
        city,
        days,
        budget,
        group_size,
        stay_type,
        preferences,
        season
    ):
        prompt = build_itinerary_prompt(
            city, days, budget, group_size, stay_type, preferences, season
        )

        response = self.model.generate_content(prompt)

        text = response.text

        try:
            # Try to extract JSON
            start = text.find("{")
            end = text.rfind("}") + 1
            json_text = text[start:end]
            return json.loads(json_text)
        except:
            return {"error": "Failed to parse Gemini response"}

_generator = None

def generate_itinerary(
    city,
    days,
    budget,
    group_size,
    stay_type,
    preferences,
    season
):
    global _generator
    if _generator is None:
        _generator = GeminiItineraryGenerator()

    return _generator.generate_itinerary(
        city,
        days,
        budget,
        group_size,
        stay_type,
        preferences,
        season
    )
"""
Prompt builder for OpenAI itinerary generation.
Creates well-structured prompts that yield consistent JSON responses.
"""

from typing import List, Dict, Any


def build_itinerary_prompt(
    city: str,
    days: int,
    budget: int,
    group_size: int,
    stay_type: str,
    preferences: List[str],
    season: str
) -> str:
    """
    Build a detailed prompt for OpenAI to generate a travel itinerary.
    
    Args:
        city: Destination city
        days: Number of days
        budget: Total budget in INR
        group_size: Number of travelers
        stay_type: Budget/Standard/Premium
        preferences: List of preferences (Adventure, Cultural, Food, Nature, Relaxed)
        season: Summer/Winter/Monsoon
        
    Returns:
        Formatted prompt string
    """
    
    preferences_str = ", ".join(preferences) if preferences else "General exploration"
    per_person_per_day = budget / (days * group_size) if days > 0 and group_size > 0 else 0
    
    # Season-specific tips
    season_tips = {
        "Summer": "Summer can be hot - prioritize morning activities, suggest indoor options for afternoon, emphasize hydration and sun protection",
        "Winter": "Winter is pleasant - maximize outdoor activities, suggest early starts for better light, recommend warm local cuisine",
        "Monsoon": "Monsoon brings rain - include indoor backup plans, suggest rain-friendly activities, mention the beauty of lush greenery"
    }
    
    # Stay type budget guidance
    stay_budget = {
        "Budget": "20-25% of daily budget",
        "Standard": "30-35% of daily budget",
        "Premium": "40-50% of daily budget"
    }
    
    prompt = f"""You are an expert travel planner specializing in student-friendly trips in India. Create a detailed {days}-day itinerary for {city}.

TRIP DETAILS:
- Destination: {city}
- Duration: {days} days
- Total Budget: ₹{budget:,} (approximately ₹{per_person_per_day:,.0f} per person per day)
- Group Size: {group_size} traveler(s)
- Accommodation Type: {stay_type} (should cost around {stay_budget.get(stay_type, '25-30%')} of daily budget)
- Travel Preferences: {preferences_str}
- Season: {season} ({season_tips.get(season, "Plan according to weather")})

REQUIREMENTS:
1. Be PRACTICAL and REALISTIC - consider travel time between locations
2. Be BUDGET-CONSCIOUS - prioritize student-friendly options
3. Include SPECIFIC place names that actually exist in {city}
4. Provide approximate costs in ₹ for activities and meals
5. Include at least one hidden gem or local experience per day
6. Respect the budget constraints - total daily spend should roughly match ₹{per_person_per_day:,.0f} per person
7. Do NOT repeat the same activity on multiple days
8. Keep travel distances reasonable (max 2-3 locations per day)

RESPONSE FORMAT:
Return a VALID JSON object with this exact structure. Do not include any text outside the JSON.

{{
  "city": "{city}",
  "days": {days},
  "total_budget": {budget},
  "itinerary": [
    {{
      "day": 1,
      "title": "Day 1: [Descriptive Title]",
      "morning": {{
        "activity": "Detailed morning activity description",
        "place": "Specific place name",
        "cost": 500,
        "duration": "2-3 hours",
        "tip": "Student tip for this activity"
      }},
      "lunch": {{
        "suggestion": "Restaurant name",
        "cuisine": "Type of cuisine",
        "cost_per_person": 250,
        "tip": "What to order or budget tip"
      }},
      "afternoon": {{
        "activity": "Afternoon activity description",
        "place": "Specific place name",
        "cost": 400,
        "duration": "2-3 hours",
        "tip": "Student tip"
      }},
      "evening": {{
        "activity": "Evening activity description",
        "place": "Specific place name",
        "cost": 300,
        "duration": "2 hours",
        "tip": "Student tip"
      }},
      "dinner": {{
        "suggestion": "Restaurant name",
        "cuisine": "Type of cuisine",
        "cost_per_person": 300,
        "tip": "What to order"
      }},
      "daily_budget_tip": "Overall money-saving tip for this day",
      "transport_tip": "How to get around efficiently this day"
    }}
  ],
  "summary": {{
    "total_estimated_cost": {budget},
    "budget_friendly_rating": "High/Medium/Low",
    "best_for": "What this trip is best suited for",
    "packing_tips": ["Tip 1", "Tip 2", "Tip 3"],
    "local_etiquette": "Cultural tip for {city}"
  }}
}}

IMPORTANT:
- All costs must be realistic for students in India
- Activities should match the preferences: {preferences_str}
- Consider the season: {season}
- Return ONLY the JSON object, no other text
- Ensure the JSON is valid and complete
"""

    return prompt


def validate_itinerary_response(response: Dict[str, Any]) -> bool:
    """
    Validate that the response has the required structure.
    
    Args:
        response: Parsed JSON from OpenAI
        
    Returns:
        True if valid, False otherwise
    """
    try:
        # Check required top-level fields
        if not all(k in response for k in ["city", "days", "itinerary"]):
            return False
        
        # Check itinerary exists and has correct number of days
        if not isinstance(response["itinerary"], list) or len(response["itinerary"]) == 0:
            return False
        
        # Check first day has required fields
        first_day = response["itinerary"][0]
        required_day_fields = ["day", "title", "morning", "afternoon", "evening", "dinner"]
        
        if not all(field in first_day for field in required_day_fields):
            return False
        
        # Check morning has required subfields
        morning = first_day["morning"]
        if not all(k in morning for k in ["activity", "place", "cost", "tip"]):
            return False
        
        return True
        
    except (KeyError, TypeError, AttributeError):
        return False
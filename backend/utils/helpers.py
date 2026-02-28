"""
Utility helper functions for the Pilot backend.
"""

import json
import random
from typing import Dict, Any, List, Optional
from datetime import datetime, date


def format_currency(amount: float) -> str:
    """Format amount as Indian currency."""
    return f"₹{amount:,.0f}"


def calculate_days(start_date: date, end_date: date) -> int:
    """Calculate number of days between dates."""
    return (end_date - start_date).days + 1


def safe_json_loads(json_str: str, default: Any = None) -> Optional[Dict]:
    """Safely load JSON with error handling."""
    try:
        return json.loads(json_str)
    except (json.JSONDecodeError, TypeError):
        return default


def generate_trip_id() -> str:
    """Generate a unique trip ID."""
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    random_num = random.randint(1000, 9999)
    return f"TRIP_{timestamp}_{random_num}"


def validate_email(email: str) -> bool:
    """Simple email validation."""
    import re
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return bool(re.match(pattern, email))
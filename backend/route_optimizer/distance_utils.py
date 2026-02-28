"""
Distance calculation utilities for route optimization.
Uses Haversine formula for accurate distance between coordinates.
"""

import math
import numpy as np
from typing import Tuple


def haversine_distance(coord1: Tuple[float, float], coord2: Tuple[float, float]) -> float:
    """
    Calculate the great-circle distance between two points on Earth.
    
    Args:
        coord1: Tuple of (lat1, lon1) in degrees
        coord2: Tuple of (lat2, lon2) in degrees
        
    Returns:
        Distance in kilometers
    """
    R = 6371  # Earth's radius in kilometers
    
    lat1, lon1 = math.radians(coord1[0]), math.radians(coord1[1])
    lat2, lon2 = math.radians(coord2[0]), math.radians(coord2[1])
    
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    c = 2 * math.asin(math.sqrt(a))
    
    return R * c


def calculate_distance_matrix(coordinates: list) -> np.ndarray:
    """
    Calculate distance matrix for all coordinates.
    
    Args:
        coordinates: List of (lat, lon) tuples
        
    Returns:
        NxN distance matrix in kilometers
    """
    n = len(coordinates)
    dist_matrix = np.zeros((n, n))
    
    for i in range(n):
        for j in range(i + 1, n):
            dist = haversine_distance(coordinates[i], coordinates[j])
            dist_matrix[i][j] = dist
            dist_matrix[j][i] = dist
    
    return dist_matrix


def estimate_travel_time(distance_km: float, avg_speed_kmh: float = 35) -> int:
    """
    Estimate travel time in minutes.
    
    Args:
        distance_km: Distance in kilometers
        avg_speed_kmh: Average speed in km/h (default 35 for urban/intercity)
        
    Returns:
        Travel time in minutes
    """
    hours = distance_km / avg_speed_kmh
    minutes = int(hours * 60)
    return max(minutes, 5)  # Minimum 5 minutes
"""
Main route optimization module.
Takes list of stops and returns optimized order with travel times.
"""

import random
from typing import List, Dict, Any, Tuple
from .tsp_solver import TSPSolver
from .distance_utils import estimate_travel_time


def generate_demo_coordinates(city: str, num_stops: int) -> List[Tuple[float, float]]:
    """
    Generate realistic demo coordinates for a city.
    
    Args:
        city: City name
        num_stops: Number of stops needed
        
    Returns:
        List of (lat, lon) coordinates
    """
    # Base coordinates for Indian cities
    city_centers = {
        "manali": (32.2396, 77.1887),
        "goa": (15.2993, 74.1240),
        "ooty": (11.4102, 76.6950),
        "mumbai": (19.0760, 72.8777),
        "karnataka": (12.9716, 77.5946),  # Bangalore center
        "jaipur": (26.9124, 75.7873),
        "delhi": (28.6139, 77.2090),
        "agra": (27.1767, 78.0081),
        "varanasi": (25.3176, 82.9739),
        "chennai": (13.0827, 80.2707),
        "kolkata": (22.5726, 88.3639),
        "hyderabad": (17.3850, 78.4867),
    }
    
    # Default to Manali if city not found
    center = city_centers.get(city.lower(), (32.2396, 77.1887))
    
    # Generate points within ~10km radius
    coordinates = []
    for i in range(num_stops):
        lat_offset = random.uniform(-0.09, 0.09)  # ~10km in latitude
        lon_offset = random.uniform(-0.12, 0.12)  # ~10km in longitude (adjusts for longitude scaling)
        
        lat = center[0] + lat_offset
        lon = center[1] + lon_offset
        
        coordinates.append((lat, lon))
    
    return coordinates


def optimize_route(
    stops: List[str],
    city: str,
    preferences: List[str] = None
) -> Dict[str, Any]:
    """
    Optimize the route order using TSP.
    
    Args:
        stops: List of stop names
        city: City name for coordinate generation
        preferences: Travel preferences (unused but kept for API consistency)
        
    Returns:
        Dictionary with optimized route data
    """
    n = len(stops)
    if n <= 1:
        return {
            "stops": stops,
            "times": [],
            "total_km": 0,
            "map_data": None,
            "optimized_order": list(range(n))
        }
    
    # Generate demo coordinates for each stop
    coordinates = generate_demo_coordinates(city, n)
    
    # Solve TSP
    solver = TSPSolver(coordinates)
    optimal_order, total_distance = solver.solve(optimize=True)
    
    # Reorder stops according to optimal path
    ordered_stops = [stops[i] for i in optimal_order]
    ordered_coords = [coordinates[i] for i in optimal_order]
    
    # Calculate travel times between consecutive stops
    times = []
    for i in range(len(optimal_order) - 1):
        from_idx = optimal_order[i]
        to_idx = optimal_order[i + 1]
        dist = solver.dist_matrix[from_idx][to_idx]
        travel_min = estimate_travel_time(dist)
        times.append(f"{travel_min} min")
    
    # Create map data for visualization
    map_df = None
    if ordered_coords:
        import pandas as pd
        map_df = pd.DataFrame({
            "lat": [coord[0] for coord in ordered_coords],
            "lon": [coord[1] for coord in ordered_coords],
        })
    
    return {
        "stops": ordered_stops,
        "times": times,
        "total_km": round(total_distance, 1),
        "map_data": map_df,
        "optimized_order": optimal_order,
        "coordinates": ordered_coords
    }


def get_route_summary(route_data: Dict[str, Any]) -> str:
    """
    Generate a human-readable summary of the route.
    
    Args:
        route_data: Route data from optimize_route
        
    Returns:
        Formatted summary string
    """
    stops = route_data["stops"]
    total_km = route_data["total_km"]
    times = route_data["times"]
    
    summary = f"📍 Optimized Route ({len(stops)} stops, {total_km} km total)\n\n"
    summary += f"1. {stops[0]} (Start)\n"
    
    for i in range(1, len(stops)):
        time_info = f" - {times[i-1]} from previous" if i-1 < len(times) else ""
        summary += f"{i+1}. {stops[i]}{time_info}\n"
    
    return summary
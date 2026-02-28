"""
TSP solver using Nearest Neighbor + 2-opt optimization.
"""

import numpy as np
from typing import List, Tuple
from .distance_utils import calculate_distance_matrix


class TSPSolver:
    """
    Solves Traveling Salesman Problem using heuristic methods.
    """
    
    def __init__(self, coordinates: List[Tuple[float, float]]):
        """
        Initialize solver with coordinates.
        
        Args:
            coordinates: List of (lat, lon) tuples
        """
        self.coordinates = coordinates
        self.n = len(coordinates)
        self.dist_matrix = calculate_distance_matrix(coordinates)
    
    def nearest_neighbor(self, start_idx: int = 0) -> List[int]:
        """
        Generate initial solution using nearest neighbor heuristic.
        
        Args:
            start_idx: Starting node index
            
        Returns:
            List of node indices in visit order
        """
        unvisited = set(range(self.n))
        tour = [start_idx]
        unvisited.remove(start_idx)
        
        current = start_idx
        while unvisited:
            # Find nearest unvisited node
            nearest = min(unvisited, key=lambda x: self.dist_matrix[current][x])
            tour.append(nearest)
            unvisited.remove(nearest)
            current = nearest
        
        return tour
    
    def calculate_tour_distance(self, tour: List[int]) -> float:
        """
        Calculate total distance of a tour.
        
        Args:
            tour: List of node indices in order
            
        Returns:
            Total distance in kilometers
        """
        total = 0
        for i in range(len(tour) - 1):
            total += self.dist_matrix[tour[i]][tour[i + 1]]
        # Add return to start if needed (completing the cycle)
        total += self.dist_matrix[tour[-1]][tour[0]]
        return total
    
    def two_opt_swap(self, tour: List[int], i: int, j: int) -> List[int]:
        """
        Perform 2-opt swap by reversing segment between i and j.
        """
        new_tour = tour[:i] + tour[i:j + 1][::-1] + tour[j + 1:]
        return new_tour
    
    def two_opt(self, tour: List[int], max_iterations: int = 100) -> List[int]:
        """
        Improve tour using 2-opt local search.
        
        Args:
            tour: Initial tour
            max_iterations: Maximum iterations
            
        Returns:
            Optimized tour
        """
        best_tour = tour.copy()
        best_distance = self.calculate_tour_distance(best_tour)
        
        improved = True
        iterations = 0
        
        while improved and iterations < max_iterations:
            improved = False
            iterations += 1
            
            for i in range(1, self.n - 2):
                for j in range(i + 1, self.n - 1):
                    # Skip if swapping would create same tour
                    if j - i == 1:
                        continue
                    
                    new_tour = self.two_opt_swap(best_tour, i, j)
                    new_distance = self.calculate_tour_distance(new_tour)
                    
                    if new_distance < best_distance - 1e-10:  # Small epsilon
                        best_tour = new_tour
                        best_distance = new_distance
                        improved = True
                        break
                
                if improved:
                    break
        
        return best_tour
    
    def solve(self, optimize: bool = True) -> Tuple[List[int], float]:
        """
        Solve TSP and return optimized tour.
        
        Args:
            optimize: Whether to apply 2-opt optimization
            
        Returns:
            Tuple of (tour indices, total distance)
        """
        # Try different start points and pick best
        best_tour = None
        best_distance = float('inf')
        
        # Test first few nodes as start points
        for start in range(min(3, self.n)):
            tour = self.nearest_neighbor(start)
            
            if optimize:
                tour = self.two_opt(tour)
            
            distance = self.calculate_tour_distance(tour)
            
            if distance < best_distance:
                best_tour = tour
                best_distance = distance
        
        return best_tour, best_distance
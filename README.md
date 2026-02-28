# ✈️ Pilot – AI Travel Co-Pilot

Pilot is an end-to-end AI-powered student travel planning system that combines **Machine Learning**, **Route Optimization Algorithms**, and **Generative AI** to create personalized, budget-aware travel plans.

It predicts trip costs using ML regression, optimizes multi-stop routes using the Travelling Salesman Problem (TSP), and generates dynamic day-wise itineraries using an LLM.

---

## 🚀 Features

### 💰 1. ML-Based Cost Prediction
- XGBoost regression model
- Budget feasibility scoring
- Cost breakdown (Accommodation, Transport, Food, Activities, Misc)
- Confidence indicator

### 🗺️ 2. Route Optimization
- Travelling Salesman Problem (TSP)
- 2-opt optimization improvement
- Haversine distance calculation
- Estimated travel time between stops
- Optimized stop order visualization

### 💎 3. Hidden Gem Discovery
- Curated off-beat destination recommendations
- Rating-based suggestions
- Localized exploration support

### 📋 4. AI-Generated Itinerary
- Dynamic day-wise travel plan
- Morning / Afternoon / Evening structured schedule
- Budget-conscious recommendations
- Travel tips & transport suggestions

### 📥 5. PDF Export
- Download complete travel plan
- Includes cost breakdown, optimized route, gems & itinerary
- Clean formatted document using ReportLab

### 🔐 6. Authentication System
- Secure login & signup
- Demo credentials available
- User trip history
- Session-based state management

---

## 🧠 Tech Stack

### Frontend
- Streamlit
- Custom CSS (modern pastel UI)

### Backend
- Python (Modular architecture)
- Pandas / NumPy
- ReportLab (PDF generation)

### Machine Learning
- XGBoost Regression
- Feature Engineering pipeline
- Model artifact loading

### Optimization Algorithms
- Travelling Salesman Problem (TSP)
- 2-opt local optimization
- Haversine distance computation

### Generative AI
- LLM-based itinerary generation
- Structured JSON parsing
- Fallback template system

---

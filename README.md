# 🏍 Royal Enfield AI Demand Prediction Dashboard

An interactive Machine Learning web application built using Flask,
Python, Scikit-learn, and Chart.js that predicts bike demand based on
weather conditions.

------------------------------------------------------------------------

## 🚀 Project Overview

This application:

-   Trains a Linear Regression model
-   Predicts bike demand based on:
    -   Temperature
    -   Humidity
    -   Wind Speed
    -   Weather Condition
-   Displays:
    -   Model Score (R²)
    -   Predicted Demand
    -   Actual vs Predicted graph
    -   Feature Importance chart

------------------------------------------------------------------------

## 🧠 Machine Learning Details

-   Model Used: LinearRegression
-   Dataset: Synthetic dataset (200 samples)
-   Train-Test Split: 80-20
-   Evaluation Metric: R² Score
-   Weather Encoding:
    -   1 → Clear
    -   2 → Cloudy
    -   3 → Rainy

------------------------------------------------------------------------

## 🛠 Tech Stack

-   Backend: Python, Flask
-   Machine Learning: Scikit-learn
-   Data Handling: Pandas, NumPy
-   Frontend: HTML, CSS, JavaScript
-   Visualization: Chart.js

------------------------------------------------------------------------

## 📁 Project Structure

Royal-Enfield-AI-Dashboard/ │ ├── app.py ├── README.md └──
requirements.txt

------------------------------------------------------------------------

## ⚙ Installation & Setup

### 1️⃣ Clone Repository

git clone
https://github.com/your-username/royal-enfield-ai-dashboard.git cd
royal-enfield-ai-dashboard

### 2️⃣ Install Dependencies

pip install -r requirements.txt

OR

pip install flask numpy pandas scikit-learn

### 3️⃣ Run Application

python app.py

Open in browser: http://127.0.0.1:5000/

------------------------------------------------------------------------

## 📈 Sample Model Logic

Demand =

50 + (Temperature × 10) - (Humidity × 2) - (WindSpeed × 1.5) - (Weather
× 20) + Noise

------------------------------------------------------------------------

## 🎯 Key Learning Outcomes

-   Built end-to-end ML web application
-   Integrated ML model with Flask API
-   Implemented AJAX-based prediction system
-   Created dynamic visualizations using Chart.js
-   Designed modern AI-style dashboard

------------------------------------------------------------------------

## 🔥 Future Improvements

-   Add real-world dataset
-   Add model comparison (Random Forest, XGBoost)
-   Deploy on Render / Railway / AWS
-   Add authentication
-   Add data upload feature

------------------------------------------------------------------------

## 👨‍💻 Author

Rubeshkanna Ravichandran

Aspiring Data Scientist \| AI & ML Enthusiast\

Python \| SQL \| Power BI \| Machine Learning


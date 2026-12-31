# 🫀 CHD Fuzzy Expert System

A Python-based expert system for predicting Coronary Heart Disease (CHD) using fuzzy logic techniques.

---

## 🚀 Overview

This project implements a **Fuzzy Inference System (FIS)** to evaluate heart disease risk based on:

- Blood Pressure (BP)
- Cholesterol Level (Chol)
- Heart Rate (HR)

The system uses both:
- Mamdani inference (Centroid)
- Sugeno inference

---

## 🧠 Features

- Fuzzification of medical inputs
- Rule-based inference system
- Mamdani + Sugeno outputs
- Hedge-modified fuzzy logic (Indeed / Somewhat)
- Sensitivity analysis
- Visualization of:
  - Membership functions
  - Output aggregation
  - 3D surface
- CSV export of results

---

## 🧪 Sample Outputs

### 🔹 Membership Functions
![Membership](Outputs/membership_bp.png)

### 🔹 Aggregated Output
![Output](Outputs/person_1_aggregated_base.png)

### 🔹 Sensitivity Analysis
![Sensitivity](Outputs/sensitivity_analysis.png)

---

## 🧱 System Components

- Membership Functions:
  - Triangular (trimf)
  - Trapezoidal (trapmf)
- Rule Evaluation (min operator)
- Aggregation (max operator)
- Defuzzification:
  - Centroid (COG)
  - Sugeno weighted average

---

## 🛠️ Technologies

- Python 3
- NumPy
- Pandas
- Matplotlib

---

## ▶️ How to Run

From the repository root, install the required libraries and run the script:

```bash
python -m pip install "numpy>=2.0" pandas matplotlib
python HealthWise.py
```

NumPy 2.0 or later is required because the centroid calculation uses `numpy.trapezoid`.

---

## 📊 Output

Running `HealthWise.py` creates `chd_project_outputs/` beside the script for new results. The repository's `Outputs/` directory contains sample outputs.

The system generates:
- CSV files (results, rules, fuzzification)
- PNG plots (graphs)
- Execution summary (text file)

---

## 📌 Notes

- Uses linguistic labels: Healthy / Middle / Sick
- Includes hedge logic:
  - Indeed Healthy (μ²)
  - Somewhat Sick (√μ)

---

## 👨‍💻 Author

Fawaz Mohammed Alwahidi

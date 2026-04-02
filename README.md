# AIRMAN Student Risk Prediction

An end-to-end data science solution to identify at-risk students in aviation programs. This repository provides a complete pipeline from synthetic data generation to product-ready inference.

## 📁 Repository Structure
```text
├── data/
│   ├── generate_data.py       # Script to create synthetic dataset
│   ├── student_data.csv       # Raw student features
│   └── sample_output.json     # Example of model-generated risk reports
├── notebooks/
│   ├── eda.ipynb              # In-depth EDA & Data Quality Audit
│   └── process.ipynb          # Modeling & Evaluation notebook
├── src/
│   ├── inference_engine.py    # Logic for risk scores & recommendations
│   └── preprocess.py          # Data cleaning & pipeline utilities
├── report.md                  # MANDATORY: Final assessment report
└── README.md                  # User guide
```

## 🚀 Quick Start
1.  **Install Dependencies:**
    `pip install pandas numpy scikit-learn matplotlib seaborn`
2.  **Generate Data:**
    `python data/generate_data.py`
3.  **Run Analysis:**
    Open `notebooks/eda.ipynb` to see the data quality audit and initial drivers.
4.  **Train & Predict:**
    Open `notebooks/process.ipynb` to train the Random Forest model and see individual risk reports.

## 📊 Key Highlights
*   **Predictive Recall:** High-recall (0.88+) for 'Critical' students, ensuring no high-risk case is missed.
*   **Product Layer:** Automatic derivation of **Top 3 Risk Factors** and structured instructor recommendations.
*   **Realistic Imbalance:** Correctly handles 15% minority risk distribution using `class_weight='balanced'`.

## 📝 Dataset Assumptions
*   **Behavioral Dominance:** Attendance and missed sessions are primary leading indicators of risk.
*   **Score Integrity:** 5% missingness is handled via median imputation to maintain technical rating integrity.
*   **Risk Categorization:** Defined based on a combination of performance (technical) and engagement (behavioral) thresholds.

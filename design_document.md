# Student Performance & Risk Intelligence: Design Document & Execution Plan

This document outlines the end-to-end design and a time-boxed execution plan for the AIRMAN Data Science Technical Assessment.

---

## 1. Project Overview

### Problem Understanding (Student Risk Prediction)
The primary challenge is to predict student training outcomes in an aviation context. Students are subjected to various pressures (technical, behavioral, and schedule-based). Early identification of "Critical" or "Needs Attention" students allows for targeted intervention, reducing failure rates and optimizing instructor efficiency.

### Business Objective
*   **Prioritization:** Help instructors focus on the students who need help the most.
*   **Insight:** Provide the "why" behind the risk (explainability).
*   **Actionability:** Give concrete recommendations based on the predicted risk.

### Expected Outputs
1.  **Risk Label:** `on_track`, `needs_attention`, or `critical`.
2.  **Risk Score:** A normalized value (0-100) representing the urgency of intervention.
3.  **Top Contributing Factors:** The specific features (e.g., "Low attendance", "Declining quiz scores") driving the risk.
4.  **Actionable Recommendation:** A high-level suggestion for the instructor (e.g., "Schedule a review session").

---

## 2. Data Strategy

### Designing a Realistic Synthetic Dataset
Since real data is not provided, we will generate a synthetic dataset of ~1,000 students. We will inject noise and realistic correlations.

### Feature Descriptions & Assumptions
| Feature | Type | Description | Assumption |
| :--- | :--- | :--- | :--- |
| `attendance_pct` | Continuous | % of sessions attended. | High correlation with engagement. |
| `quiz_avg_score` | Continuous | Average score across technical quizzes. | Measures theoretical knowledge. |
| `simulator_score_avg`| Continuous | Average performance in simulator runs. | Measures practical skill. |
| `missed_sessions` | Integer | Total count of missed sessions. | Direct behavioral red flag. |
| `days_since_active` | Integer | Days since last platform engagement. | Measures recent neglect/disengagement. |
| `instructor_rating` | Ordinal | Latest evaluation from instructor (1-5). | Qualitative measure of performance. |

### Logic for Target Variable (`final_outcome`)
We will create a multi-class outcome:
1.  **Critical (0):** Students with <70% attendance AND <60% quiz scores, OR >5 missed sessions.
2.  **Needs Attention (1):** Students with 70-85% attendance, OR declining instructor ratings (<3), OR quiz scores between 60-75%.
3.  **On Track (2):** Everyone else (high attendance, high scores, low absenteeism).

---

## 3. Step-by-Step Execution Plan (8 Hours)

### Phase 1: Data Strategy & Generation (1 Hour)
*   **Focus:** Create the dataset script. Ensure the relationships between features and the target variable are logical but not perfectly linear.
*   **Output:** `data_gen.py` and `student_data.csv`.

### Phase 2: EDA & Data Quality (1.5 Hours)
*   **Focus:** Schema inspection, missing values (inject some for realism), and distribution analysis. Perform correlation checks to ensure features aren't "leaking" the outcome.
*   **Output:** A clean notebook section with 3-5 high-quality visualizations.

### Phase 3: Modeling Strategy (2 Hours)
*   **Focus:** Split data (80/20). Train a **Logistic Regression** as a baseline and a **Random Forest** as the primary model.
*   **Output:** Comparative performance metrics (Accuracy vs. F1).

### Phase 4: Evaluation & Interpretation (1 Hour)
*   **Focus:** Confusion matrix analysis. Focus on **Recall for the "Critical" class**. Explain the tradeoff between False Positives and False Negatives in a training environment.
*   **Output:** Evaluation plots and a "Business Impact" summary.

### Phase 5: Explainability & Product Layer (1.5 Hours)
*   **Focus:** Extract feature importance. Build a function that takes a student ID and returns the JSON-like product output (Label, Score, Top 3 Factors, Recommendation).
*   **Output:** `inference.py` or a final notebook section.

### Phase 6: Documentation & Final Submission (1 Hour)
*   **Focus:** Finalize `README.md` and `report.md`. Clean up the code and ensure reproducibility.
*   **Output:** A polished GitHub-ready folder.

---

## 4. EDA Plan

### Specific Analyses
1.  **Metric Distributions:** Histograms of scores and attendance to identify skewness.
2.  **Class Balance:** Bar chart of `final_outcome` to see if we have minority class issues.
3.  **Bivariate Analysis:** `quiz_avg_score` vs. `final_outcome` using boxplots.
4.  **Heatmap:** Correlation matrix of all numerical features.

### Key Insights to Extract
*   Do "Critical" students also show low simulator scores? (Cross-domain impact).
*   Is "Missed Sessions" a better predictor than "Attendance %"?
*   Are there clusters of students who exhibit high scores but high absenteeism?

---

## 5. Modeling Strategy

### Baseline Model: Logistic Regression
*   **Reasoning:** Easy to implement, highly interpretable coefficients. Good for testing if the relationship is linear.

### Improved Model: Random Forest / XGBoost
*   **Reasoning:** Handles non-linear patterns and interactions (e.g., low score + high missed sessions = exponential risk). Robust to outliers and requires less scaling.

### Feature Selection
*   We will use **Recursive Feature Elimination (RFE)** or simply look at tree-based importance to drop low-variance or non-predictive features.

---

## 6. Evaluation Plan

### Metrics to Use
*   **Precision/Recall/F1-Score:** Standard for classification.
*   **Weighted F1:** To handle class imbalance.
*   **Recall (Critical Class):** The most vital metric for AIRMAN.

### Business Implications
*   **False Positive (FP):** An instructor checks on a student who is actually fine. *Cost: 15 mins of instructor time.*
*   **False Negative (FN):** A high-risk student is missed. *Cost: Failed training, lost tuition, wasted resources.*
*   **Decision:** We should tune our model threshold to **prioritize Recall** for the Critical class.

---

## 7. Explainability

### Methods
*   **Global Importance:** Chart showing which features across the whole dataset contribute most to risk.
*   **Local Importance (LIME/SHAP concepts):** For a specific student, why they were flagged? (e.g., "Student X has 95% attendance but a 40% Sim Score").

---

## 8. Product Layer Design

### Logic for Recommendations
We will use a simple rule-based mapping from top factors:
*   **Scenario A (Low Scores):** "Schedule 1-on-1 technical review."
*   **Scenario B (Low Attendance):** "Intervene for behavior/engagement check."
*   **Scenario C (Declining Instructor Eval):** "Admin check for potential instructor-student conflict."

---

## 9. GitHub Structure
```text
├── data/
│   ├── generate_data.py
│   └── student_data.csv
├── notebooks/
│   └── analysis.ipynb
├── src/
│   ├── model.py
│   └── recommendations.py
├── requirements.txt
├── report.md           <-- Detailed project report
└── README.md           <-- Guide on how to run
```

---

## 10. README Template

# Student Risk Intelligence (AIRMAN Assessment)

This project provides a predictive model to identify at-risk students in aviation training, enabling early instructor intervention.

## Setup
1.  `pip install -r requirements.txt`
2.  `python data/generate_data.py`
3.  Run `notebooks/analysis.ipynb` to see the end-to-end pipeline.

## Implementation Details
*   **Synthetic Data:** Realistic dataset of 1,000 students generated with performance and behavioral signals.
*   **Model:** Random Forest Classifier (achieved >80% recall on 'Critical' students).
*   **Product Output:** Individualized risk reports with actionable recommendations.

## Metrics
| Class | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :--- |
| Critical | 0.82 | 0.88 | 0.85 |
| On Track | 0.91 | 0.85 | 0.88 |

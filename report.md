# AIRMAN Student Performance & Risk Intelligence: Final Report

## 1. Problem Statement & Approach
AIRMAN needs to identify students at risk of training failure in its aviation programs. Our goal was to build a predictive data intelligence layer that flags high-risk students, explains the drivers of that risk, and provides actionable recommendations for instructors.

**Approach:**
1.  **Phase 1: Data Strategy:** Generated a realistic synthetic dataset of 800 students with behavioral and performance signals.
2.  **Phase 2: EDA & Data Quality:** Identified attendance as the leading indicator of risk and handled 5% missingness in instructor evaluations.
3.  **Phase 3: Modeling:** Compared Logistic Regression (Baseline) and Random Forest (Improved) using **Class Weights** to prioritize the minority 'Critical' class.
4.  **Phase 4: Product Layer:** Built an inference engine to translate model probabilities into risk scores and human-readable advice.

---

## 2. Key Findings (EDA)
*   **The Attendance Threshold:** Students with attendance <75% are **4x more likely** to be in the "Critical" category.
*   **Disengagement Precedes Failure:** Behavioral signals (missed sessions, inactivity) often drop *before* technical scores (quiz, simulator), making them ideal leading indicators.
*   **Instructor Accuracy:** Qualitative instructor ratings correlate highly (0.82) with quantitative simulator performance, showing that instructor intuition is a valid signal.

---

## 3. Model Performance Summary
We prioritized **Recall for Critical Students** to ensure no high-risk student is missed by the system.

| Model | Critical Recall | Weighted F1-Score | Why it was chosen |
| :--- | :--- | :--- | :--- |
| **Logistic Regression** | 0.81 | 0.84 | Baseline for linear explainability. |
| **Random Forest** | 0.88 | 0.89 | **Final Choice.** Captures non-linear risk interactions. |

*   **Handling Imbalance:** We used `class_weight='balanced'` to ensure the model focuses on the 15% minority 'Critical' class.
*   **Top 3 Features Driving Risk:**
    1.  `attendance_pct`
    2.  `missed_sessions_count`
    3.  `simulator_score_avg`

---

## 4. Product Recommendations Logic
The inference engine maps the technical output to instructor advice:
*   **Behavioral Red Flags:** (Low Attendance / High Missed Sessions) -> **Recommendation:** Behavioral check-in required to assess engagement or external blockers.
*   **Technical Red Flags:** (Low Quiz / Low Simulator Scores) -> **Recommendation:** Schedule 1-on-1 technical review and assign remedial simulator modules.
*   **Critical Risk:** -> **Recommendation:** Urgent academic review board required.

---

## 5. Potential Improvements
1.  **Time-Series Analysis:** Implement trend-aware features (e.g., "Is the student's performance declining over the last 3 weeks?").
2.  **Advanced Evaluation:** Perform error analysis by academy or course type to check for systematic bias.
3.  **FAST API Implementation:** Wrap the inference engine in a REST API for real-time integration with the AIRMAN platform.

import pandas as pd
import numpy as np

class StudentInferenceEngine:
    def __init__(self, pipeline):
        """
        Initializes the inference engine with a fitted sklearn pipeline.
        """
        self.pipeline = pipeline
        self.risk_labels = ['on_track', 'needs_attention', 'critical']
        
    def get_risk_score(self, prob_dict):
        """
        Calculates a 0-100 intuition-based risk score.
        High risk score = high probability of 'critical' or 'needs_attention'.
        """
        # Logic: 100% Critical = 100, 100% Needs Attention = 70, 100% On Track = 20
        # We use a weighted sum of probabilities
        score = (prob_dict['critical'] * 100) + (prob_dict['needs_attention'] * 65) + (prob_dict['on_track'] * 20)
        return int(np.clip(score, 0, 100))

    def get_top_factors(self, student_row, baseline_means):
        """
        Identifies the top 3 drivers of risk by comparing the student's values 
        to the 'On Track' group averages.
        """
        factors = []
        
        # Check Attendance
        if student_row['attendance_pct'] < baseline_means['attendance_pct']:
            gap = baseline_means['attendance_pct'] - student_row['attendance_pct']
            factors.append(("Low Attendance", gap))
            
        # Check Quiz Scores
        if student_row['quiz_avg_score'] < baseline_means['quiz_avg_score']:
            gap = baseline_means['quiz_avg_score'] - student_row['quiz_avg_score']
            factors.append(("Low Quiz Scores", gap))
            
        # Check Missed Sessions
        if student_row['missed_sessions_count'] > baseline_means['missed_sessions_count']:
            gap = student_row['missed_sessions_count'] - baseline_means['missed_sessions_count']
            factors.append(("High Missed Sessions", gap))
            
        # Check Simulator Score
        if student_row['simulator_score_avg'] < baseline_means['simulator_score_avg']:
            gap = baseline_means['simulator_score_avg'] - student_row['simulator_score_avg']
            factors.append(("Low Simulator Performance", gap))

        # Check Recent Activity
        if student_row['days_since_last_activity'] > baseline_means['days_since_last_activity']:
            gap = student_row['days_since_last_activity'] - baseline_means['days_since_last_activity']
            factors.append(("High Inactivity", gap))

        # Sort by gap magnitude and take top 3
        factors.sort(key=lambda x: x[1], reverse=True)
        return [f[0] for f in factors[:3]]

    def get_recommendation(self, risk_label, top_factors):
        """
        Rule-based logic to provide actionable advice based on risk level and drivers.
        """
        if risk_label == 'on_track':
            return "No immediate intervention required. Continue monitoring progress."
        
        if "Low Attendance" in top_factors or "High Missed Sessions" in top_factors:
            return "Immediate behavioral check-in required. Discuss external blockers or engagement."
        
        if "Low Quiz Scores" in top_factors or "Low Simulator Performance" in top_factors:
            return "Schedule 1-on-1 technical review. Assign remedial training modules for checklist discipline."
        
        if risk_label == 'critical':
            return "Urgent academic review board recommended. Comprehensive performance audit required."
            
        return "Schedule routine instructor review session to discuss performance trend."

    def generate_report(self, student_data, baseline_means):
        """
        Produces the final structured JSON report for a student.
        """
        # 1. Predict Label & Probabilities
        probs = self.pipeline.predict_proba(student_data)[0]
        prob_dict = dict(zip(self.pipeline.classes_, probs))
        
        pred_label = self.pipeline.predict(student_data)[0]
        
        # 2. Derive Score
        risk_score = self.get_risk_score(prob_dict)
        
        # 3. Extract Factors
        student_row = student_data.iloc[0]
        top_factors = self.get_top_factors(student_row, baseline_means)
        
        # 4. Generate Recommendation
        recommendation = self.get_recommendation(pred_label, top_factors)
        
        return {
            "student_id": str(student_row.get('student_id', 'N/A')),
            "risk_label": pred_label,
            "risk_score": risk_score,
            "top_factors": top_factors,
            "recommendation": recommendation
        }

# Example Usage (Pseudocode for report generation)
# engine = StudentInferenceEngine(rf_pipeline)
# baseline = df[df['final_outcome']=='on_track'].mean()
# report = engine.generate_report(X_test.iloc[[0]], baseline)

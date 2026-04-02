import pandas as pd
import numpy as np
import os

# Set seed for reproducibility
np.random.seed(42)

def generate_synthetic_data(num_rows=800):
    """
    Generates a realistic synthetic dataset for student risk prediction.
    """
    data = {}

    # 1. Base Identifiers
    data['student_id'] = [f"STD_{str(i).zfill(3)}" for i in range(1, num_rows + 1)]
    data['academy_id'] = np.random.choice(['ACAD_01', 'ACAD_02', 'ACAD_03', 'ACAD_04', 'ACAD_05'], num_rows)
    data['course_type'] = np.random.choice(['Ab-Initio', 'Advanced Flight', 'Navigational', 'Special Ops'], num_rows)
    data['batch'] = np.random.choice(['Alpha_2024', 'Bravo_2024', 'Gamma_2024', 'Delta_2024'], num_rows)

    # 2. Behavioral Features
    # Attendance: High generally, but with a long tail on the lower side
    data['attendance_pct'] = np.round(np.random.beta(a=10, b=1, size=num_rows) * 100, 2)
    
    # Progress: Uniform-ish but with concentration toward the end
    data['progress_pct'] = np.round(np.random.uniform(20, 100, num_rows), 2)
    
    # Days since last activity: Mostly low, some outliers
    data['days_since_last_activity'] = np.random.poisson(lam=2, size=num_rows)
    
    # Prior intervention: Only small % of students had it
    data['prior_intervention_flag'] = np.random.choice([0, 1], num_rows, p=[0.92, 0.08])

    # 3. Performance Features (Correlated with Attendance)
    # Correlation factors
    attendance_factor = (100 - data['attendance_pct']) / 100  # Higher value means lower attendance (Higher risk)
    
    # Quiz Score: Base 80, drops with low attendance
    data['quiz_avg_score'] = np.round(np.random.normal(75, 10, num_rows) - (attendance_factor * 25) + np.random.normal(0, 3, num_rows), 2)
    data['quiz_avg_score'] = np.clip(data['quiz_avg_score'], 0, 100)
    
    # Quiz attempts: Mostly 1-2, but more for lower scores
    score_penalty = (100 - data['quiz_avg_score']) / 20
    data['quiz_attempt_count'] = np.clip(np.random.poisson(lam=1.2 + score_penalty, size=num_rows), 1, 6)

    # Simulator score: Highly variable, linked to attendance & quiz score
    data['simulator_score_avg'] = np.round(np.random.normal(70, 12, num_rows) - (attendance_factor * 30) + (data['quiz_avg_score'] / 10), 2)
    data['simulator_score_avg'] = np.clip(data['simulator_score_avg'], 0, 100)

    # 4. Evaluation Ratings (Ordinal 1-5)
    data['instructor_eval_avg'] = np.clip(np.round(np.random.normal(3.5, 0.8, num_rows) - (attendance_factor * 2)), 1, 5).astype(int)
    data['technical_rating'] = np.clip(np.round(np.random.normal(3.8, 0.7, num_rows) - (attendance_factor * 1.5)), 1, 5).astype(int)
    data['non_technical_rating'] = np.clip(np.round(np.random.normal(4.0, 0.6, num_rows) - (attendance_factor * 1.0)), 1, 5).astype(int)

    # 5. Negative Indicators (Counts)
    data['missed_sessions_count'] = np.random.poisson(lam=0.5 + (attendance_factor * 5), size=num_rows)
    data['schedule_changes_count'] = np.random.poisson(lam=1.0 + (attendance_factor * 2), size=num_rows)
    data['late_submission_count'] = np.random.poisson(lam=0.3 + (attendance_factor * 4), size=num_rows)

    # 6. Target Variable Calculation (Risk Score)
    # Define a risk weight for each feature
    risk_score = (
        (100 - data['attendance_pct']) * 0.3 +
        (100 - data['quiz_avg_score']) * 0.2 +
        (100 - data['simulator_score_avg']) * 0.2 +
        data['missed_sessions_count'] * 4.0 +
        data['late_submission_count'] * 3.0 +
        (5 - data['instructor_eval_avg']) * 5.0
    )
    
    # Add noise to the risk score
    risk_score += np.random.normal(0, 10, num_rows)
    
    # Normalize risk score to 0-100 range for mapping
    # Note: We'll keep the internal risk score for mapping, but we don't output it yet.
    
    # 7. Final Outcome Assignment (Based on Risk Score Percentiles)
    # Higher risk_score = worse situation
    p85 = np.percentile(risk_score, 85) # Top 15% are high risk
    p65 = np.percentile(risk_score, 65) # Next 20% are medium risk
    
    outcomes = []
    for score in risk_score:
        if score >= p85:
            outcomes.append('critical')
        elif score >= p65:
            outcomes.append('needs_attention')
        else:
            outcomes.append('on_track')
    
    data['final_outcome'] = outcomes

    # 8. Data Injection (Missing Values & Outliers)
    df = pd.DataFrame(data)
    
    # Inject Missing Values (Approx 5%)
    cols_to_miss = ['instructor_eval_avg', 'simulator_score_avg', 'quiz_avg_score', 'days_since_last_activity']
    for col in cols_to_miss:
        mask = np.random.random(num_rows) < 0.05
        df.loc[mask, col] = np.nan
        
    # Inject Outliers
    # One student with extremely high days_since_last_activity
    df.loc[0, 'days_since_last_activity'] = 120  # Extreme outlier
    # One student with incredibly high missed sessions but 'on_track' outcome (Noise)
    df.loc[1, 'missed_sessions_count'] = 45 
    df.loc[1, 'final_outcome'] = 'on_track'

    return df

if __name__ == "__main__":
    filepath = "d:/Airman/data/student_data.csv"
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    df = generate_synthetic_data(num_rows=800)
    df.to_csv(filepath, index=False)
    
    print(f"Dataset generated successfully at: {filepath}")
    print("\nClass Distribution:")
    print(df['final_outcome'].value_counts(normalize=True) * 100)
    print("\nSample Data:")
    print(df.head())

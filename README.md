 Student Performance Prediction using Machine Learning Pipeline

 Project Overview
This project builds an end-to-end Machine Learning pipeline to predict whether a student will pass or fail based on study-related features.

 Dataset
Features:
- Study Hours
- Attendance
- Previous Marks
- Assignments
- Sleep Hours

Target:
- Result (0 = Fail, 1 = Pass)

 Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib

 Project Structure
student_pipeline_project/
│
├── data/
├── logs/
├── models/
├── outputs/
├── src/
├── run.py
├── requirements.txt
└── README.md

 Installation

pip install -r requirements.txt

 Run

python run.py

 Output Files

- student_pipeline.pkl
- metrics.txt
- classification_report.txt
- confusion_matrix.png
- roc_curve.png
- experiment_log.txt
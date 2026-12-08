# Predictive Equipment Maintenance & Failure Classification

## Project Overview
This project uses Machine Learning to predict potential machine failures and identify possible failure types based on equipment sensor data.

It aims to support predictive maintenance by identifying warning signs before equipment failure occurs.

## Objectives
- Predict whether a machine is likely to fail.
- Classify possible machine failure categories.
- Analyse equipment sensor data.
- Display predictions and model insights through an interactive dashboard.

## Dataset
The project uses the AI4I 2020 Predictive Maintenance Dataset.

- Total records: 10,000
- Features include air temperature, process temperature, rotational speed, torque, tool wear, and machine type.
- Target: Machine Failure
- Failure categories: TWF, HDF, PWF, OSF, and RNF.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Random Forest Classifier
- MultiOutputClassifier
- Streamlit
- Matplotlib and Seaborn
- Joblib

## Machine Learning Approach
1. Data loading and exploration
2. Data preprocessing
3. Feature encoding and selection
4. Model training using Random Forest
5. Failure classification using MultiOutputClassifier
6. Model evaluation
7. Interactive prediction dashboard

## Model Performance
The binary machine failure model achieved the following results on the test dataset:

| Metric | Score |
|---|---:|
| Accuracy | 98.20% |
| Precision | 76.67% |
| Recall | 67.65% |
| F1-Score | 71.88% |

Note: These results relate to the binary machine failure prediction task. Failure-type classification performance varies across categories.

## Project Structure

```text
Predictive_Maintenance/
│
├── dataset/
│   └── ai4i2020.csv
│
├── models/
│   ├── failure_model.pkl
│   ├── failure_type_model.pkl
│   └── feature_columns.pkl
│
├── app.py
├── check_dataset.py
├── eda.py
├── train_model.py
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder

```bash
cd Predictive_Maintenance
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

## Limitations
- The project uses a simulated predictive maintenance dataset.
- Model predictions are intended for educational and demonstration purposes.
- Failure categories with fewer training examples may have lower classification performance.
- The model has not been validated for real industrial equipment.

## Future Scope
- Improve failure classification for rare failure categories.
- Test the model on real-world industrial sensor data.
- Integrate real-time sensor monitoring.
- Explore additional machine learning models.
- Deploy the dashboard online.

## Project Purpose
Developed as a B.Tech Computer Science and Engineering (AI & ML) academic project.
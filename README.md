# 📊 Customer Churn Prediction System

A Machine Learning-powered web application that predicts whether a telecom customer is likely to churn based on their demographic details, service usage, billing information, and subscription history. The application provides real-time predictions through a Flask web interface and leverages SHAP (SHapley Additive Explanations) to explain the factors influencing each prediction.

---

## 🚀 Project Overview

Customer retention is one of the biggest challenges in the telecom industry. Acquiring a new customer is significantly more expensive than retaining an existing one. This project helps businesses proactively identify customers who are at risk of leaving by analyzing historical customer data and predicting churn probability.

The system is built using a Random Forest Classifier trained on the IBM Telco Customer Churn Dataset. Users can input customer information through a web interface, and the application instantly predicts whether the customer is likely to churn while also providing model confidence and explainability.

---

## ✨ Features

- Predict customer churn (Yes/No)
- Display churn probability score
- Interactive web interface
- SHAP-based Explainable AI
- Model performance metrics dashboard
- Responsive UI
- Real-time prediction
- Easy deployment with Flask

---

## 🛠 Tech Stack

### Frontend
- HTML5
- CSS3
- JavaScript

### Backend
- Flask
- Python

### Machine Learning
- Scikit-learn
- Random Forest Classifier

### Data Processing
- Pandas
- NumPy

### Explainable AI
- SHAP

### Model Serialization
- Joblib

---

## 📂 Dataset

**IBM Telco Customer Churn Dataset**

The dataset contains customer information including:

- Gender
- Senior Citizen
- Partner
- Dependents
- Tenure
- Phone Service
- Multiple Lines
- Internet Service
- Online Security
- Tech Support
- Contract Type
- Paperless Billing
- Payment Method
- Monthly Charges
- Total Charges
- Churn (Target Variable)

---

# 📌 Project Architecture

```
                     Customer Churn Prediction System

              +----------------------------------------+
              |          User (Web Browser)            |
              +-------------------+--------------------+
                                  |
                                  |
                                  ▼
              +----------------------------------------+
              |      HTML • CSS • JavaScript UI        |
              | Customer Details Input Form            |
              +-------------------+--------------------+
                                  |
                                  |
                                  ▼
              +----------------------------------------+
              |             Flask Backend              |
              |                                        |
              | • Input Validation                     |
              | • Feature Encoding                     |
              | • Data Preprocessing                   |
              | • Model Loading                        |
              | • Prediction                           |
              +-------------------+--------------------+
                                  |
                    +-------------+-------------+
                    |                           |
                    ▼                           ▼
         +--------------------+      +---------------------+
         | Random Forest ML   |      | SHAP Explainability |
         | Predict Churn      |      | Feature Importance  |
         +---------+----------+      +----------+----------+
                   |                            |
                   +-------------+--------------+
                                 |
                                 ▼
                  +-------------------------------+
                  | Prediction & Explanation      |
                  | Churn Probability             |
                  | Confidence Score              |
                  | SHAP Insights                 |
                  +-------------------------------+
```

---

## ⚙ Machine Learning Pipeline

1. Data Collection
2. Data Cleaning
3. Feature Engineering
4. Label Encoding
5. Train-Test Split
6. Model Training
7. Model Evaluation
8. Model Serialization using Joblib
9. Flask Deployment
10. Real-time Prediction

---

# 📈 Model Performance

| Metric | Score |
|---------|-------|
| ROC-AUC | **0.7625** |
| Accuracy | **67.75%** |
| Recall | **67.70%** |
| Training Samples | **1600** |

---

## 📸 Screenshots

### Home Page

```
screenshots/Home.png
```

### Prediction Result

```
screenshots/Prediction.png
```

### SHAP Explanation

```
screenshots/SHAP.png
```

### Architecture Diagram

```
screenshots/Architecture.png
```

---

# 📁 Project Structure

```
Customer-Churn-Prediction/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── model/
│   ├── model.pkl
│   ├── label_encoders.pkl
│   └── metrics.json
│
├── templates/
│   └── index.html
│
├── static/
│   ├── css/
│   ├── js/
│   └── images/
│
├── screenshots/
│
└── dataset/
```

---

# 🚀 Installation

Clone the repository

```bash
git clone https://github.com/yourusername/Customer-Churn-Prediction.git
```

Move into the project directory

```bash
cd Customer-Churn-Prediction
```

Create a virtual environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux / Mac

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
python app.py
```

Open your browser

```
http://127.0.0.1:5000
```

---

# 📊 Prediction Workflow

1. User enters customer information.
2. Flask validates the input.
3. Data is preprocessed and encoded.
4. Random Forest predicts churn probability.
5. SHAP computes feature importance.
6. Results are displayed on the dashboard.

---

# 💡 Explainable AI (SHAP)

The project integrates SHAP (SHapley Additive Explanations) to make machine learning predictions interpretable.

SHAP provides:

- Feature contribution scores
- Positive and negative impact on prediction
- Local explanation for every customer
- Transparent model decisions

---

# 📌 Future Enhancements

- Deep Learning models
- XGBoost implementation
- Customer retention recommendation engine
- Email alerts for high-risk customers
- Database integration
- User authentication
- Cloud deployment on AWS
- REST API support

---

# 🎯 Learning Outcomes

- Machine Learning Model Development
- Data Preprocessing
- Flask Web Development
- Model Deployment
- Explainable AI using SHAP
- Feature Engineering
- Git & GitHub
- End-to-End ML Project Development

---

# 👨‍💻 Author

**Sahil Bhardwaj**

Final Year B.Tech Computer Science Engineering Student

Guru Nanak Dev University, Amritsar

---

# ⭐ If you found this project helpful, please consider giving it a star!

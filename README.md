# 🎓 Student Score Predictor

> A Machine Learning web app that predicts students' **Math Scores** based on academic and demographic features — built with Scikit-learn and deployed on Streamlit Cloud.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://student-score-predictor-uqg2emjwowdasfaoe5yp4g.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?logo=scikit-learn)
![Streamlit](https://img.shields.io/badge/Streamlit-Deployed-red?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🔗 Live Demo

**👉 [student-score-predictor.streamlit.app](https://student-score-predictor-uqg2emjwowdasfaoe5yp4g.streamlit.app/)**

---

## 📌 About

This project predicts a student's **Math Score** using features like reading score, writing score, lunch type, test preparation status, and gender.

It covers the complete ML workflow:
- Data loading and cleaning with **Pandas**
- Feature encoding and engineering
- Model training with **Linear Regression (Scikit-learn)**
- Evaluation using R² Score and RMSE
- Interactive visualization with **Matplotlib**
- Live deployment with **Streamlit**

---

## ✨ Features

- 🎚️ **Interactive Prediction Form** — adjust sliders and dropdowns to get instant math score + grade
- 📊 **3 Chart Tabs** — Actual vs Predicted, Score Distributions, Test Prep Impact
- 📂 **CSV Upload** — upload your own student dataset
- 📈 **Model Metrics Panel** — R² Score, RMSE, train/test split info
- 🌙 **Dark Neon UI** — clean and professional interface

---

## 🛠️ Tech Stack

| Layer          | Tool                  |
|----------------|-----------------------|
| Language       | Python 3.x            |
| Data Handling  | Pandas, NumPy         |
| ML Model       | Scikit-learn          |
| Visualization  | Matplotlib            |
| Web App        | Streamlit             |
| Deployment     | Streamlit Cloud       |
| Dataset        | Kaggle – Students Performance in Exams |

---

## 📁 Project Structure

```
student-score-predictor/
├── app.py               ← Streamlit web app
├── predictor.py         ← Core ML script (standalone)
├── students.csv         ← Dataset
├── requirements.txt     ← Dependencies
└── README.md
```

---

## 🚀 Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/sonikadeshwal/student-score-predictor.git
cd student-score-predictor

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the app
streamlit run app.py
```

App opens at `http://localhost:8501` ✅

---

## 📊 Dataset

**Students Performance in Exams** — [Kaggle](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams)

| Feature                      | Type               |
|------------------------------|--------------------|
| gender                       | Categorical        |
| race/ethnicity               | Categorical        |
| parental level of education  | Categorical        |
| lunch                        | Categorical        |
| test preparation course      | Categorical        |
| math score                   | Numerical (Target) |
| reading score                | Numerical          |
| writing score                | Numerical          |

---

## 🤖 Model Details

| Parameter     | Value              |
|---------------|--------------------|
| Algorithm     | Linear Regression  |
| Features Used | 5                  |
| Train / Test  | 80% / 20%          |
| R² Score      | 0.66               |
| RMSE          | 7.34               |

---

## 👩‍💻 Author

**Sonika Deshwal**  
B.Tech CSE (AI & ML) — Lovely Professional University

[![LinkedIn](https://img.shields.io/badge/LinkedIn-sonikadeshwal-blue?logo=linkedin)](https://linkedin.com/in/sonikadeshwal)
[![GitHub](https://img.shields.io/badge/GitHub-sonikadeshwal-black?logo=github)](https://github.com/sonikadeshwal)
[![Portfolio](https://img.shields.io/badge/Portfolio-Visit-purple)](https://sonikadeshwal.netlify.app)

---

## 📄 License

This project is open source under the [MIT License](LICENSE).

<div align="center">
  <img src="assets/logo.png" alt="MLOps Pipeline Logo" width="200"/>
  <h1>End-to-End MLOps Pipeline</h1>
  <p><em>Machine Learning in Production: Training, API Serving, Dockerization, and CI/CD.</em></p>
  
  ![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
  ![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=FastAPI&logoColor=white)
  ![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
  ![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?style=for-the-badge&logo=github-actions&logoColor=white)
  ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
</div>

---

## 📖 About The Project

This repository demonstrates the complete lifecycle of a **Machine Learning model in Production (MLOps)**. It solves a classic business problem: **Customer Churn Prediction** (predicting if a user will cancel their subscription).

Instead of stopping at a Jupyter Notebook, this project packages the trained Random Forest model into a robust, high-performance REST API using **FastAPI**, containerizes it using **Docker**, and implements continuous testing via **GitHub Actions**.

## 🏗️ Architecture

```mermaid
graph LR
    A[train.py] -->|Trains & Saves| B(model.joblib)
    B -->|Loaded by| C{FastAPI Server}
    D[Client Request] -->|POST /predict| C
    C -->|Returns JSON| D
    
    subgraph CI/CD Pipeline
    E[GitHub Actions] -->|Runs PyTest| C
    end
    
    subgraph Docker Container
    C
    end
```

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.10+
- Docker (Optional, for containerized execution)

### 2. Installation
Clone the repository:
```bash
git clone https://github.com/karidasd/End-to-End-MLOps.git
cd End-to-End-MLOps
pip install -r requirements.txt
```

### 3. Train the Model
Before running the API, generate the model artifact:
```bash
python model/train.py
```
*(This will generate `model.joblib` in the `model/` directory)*.

### 4. Run the API (Local)
Start the FastAPI server using Uvicorn:
```bash
uvicorn api.main:app --reload
```
Navigate to `http://127.0.0.1:8000/docs` to test the API via the interactive Swagger UI!

### 5. Run via Docker 🐳
Build and run the containerized application:
```bash
docker build -t churn-mlops-api .
docker run -p 8000:8000 churn-mlops-api
```

---

<div align="center">
  <b>Built by <a href="https://karidasd.github.io/">Karydas</a></b><br>
  <i>AI & Data Science Instructor / PhD Candidate</i>
</div>

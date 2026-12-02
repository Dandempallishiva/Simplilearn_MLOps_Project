

\# Titanic MLOps Project



An end-to-end Machine Learning Operations project that predicts Titanic passenger survival using machine learning, experiment tracking, data versioning, automated testing, API development, Docker and data drift monitoring.



\## 1. Project Overview



This project demonstrates an end-to-end MLOps workflow:



\- Exploratory Data Analysis (EDA)

\- Data cleaning and feature engineering

\- Train-test splitting

\- Machine learning model training

\- Hyperparameter tuning

\- MLflow experiment tracking

\- DVC data and model versioning

\- Automated pipeline execution

\- GitHub Actions CI

\- FastAPI prediction service

\- Evidently AI data drift monitoring

\- Docker containerization



\*\*Dataset:\*\* Titanic passenger dataset  

\*\*Prediction target:\*\* Survived (0 = No, 1 = Yes)



Note: The assignment overview mentions patient readmission prediction, but the supplied dataset is Titanic. This implementation uses the supplied dataset and predicts passenger survival.



\## 2. Technology Stack



| Category | Tools |

|---|---|

| Language | Python |

| Data Analysis | Pandas, NumPy |

| Visualization | Matplotlib, Seaborn |

| Machine Learning | Scikit-learn, XGBoost |

| Hyperparameter Tuning | RandomizedSearchCV |

| Experiment Tracking | MLflow |

| Data Versioning | DVC |

| API | FastAPI, Uvicorn |

| Monitoring | Evidently AI |

| Containerization | Docker |

| Testing | Pytest |

| CI | GitHub Actions |

| Version Control | Git, GitHub |



\## 3. Project Structure



```text

Simplilearn\_MLOps\_Project/

├── .github/

│   └── workflows/

│       └── ci.yml

├── artifacts/

│   ├── best\_model.joblib

│   └── model\_metadata.json

├── data/

│   ├── raw/

│   │   └── titanic.csv

│   └── processed/

│       ├── train.csv

│       └── test.csv

├── reports/

│   ├── figures/

│   └── monitoring/

├── src/

│   ├── data\_exploration.py

│   ├── data\_preprocessing.py

│   ├── model\_training.py

│   ├── run\_pipeline.py

│   ├── api.py

│   └── monitoring.py

├── tests/

│   └── test\_pipeline.py

├── Dockerfile

├── .dockerignore

├── requirements.txt

└── README.md

```



\## 4. Installation



Clone the repository:



```bash

git clone https://github.com/Dandempallishiva/Simplilearn\_MLOps\_Project.git

cd Simplilearn\_MLOps\_Project

```



Create a virtual environment:



```bash

python -m venv .venv

```



Activate it on Windows:



```powershell

.venv\\Scripts\\Activate.ps1

```



Install dependencies:



```bash

pip install -r requirements.txt

```



\## 5. Run the MLOps Pipeline



Execute:



```bash

python src/run\_pipeline.py

```



The pipeline performs:



1\. Data exploration

2\. Data preprocessing

3\. Model training and hyperparameter tuning

4\. Model evaluation

5\. MLflow experiment logging



\## 6. Model Training and Evaluation



The project evaluates:



\- Logistic Regression

\- Random Forest

\- XGBoost



RandomizedSearchCV with five-fold stratified cross-validation is used for hyperparameter tuning.



The best model is selected using cross-validation ROC-AUC.



\### Best Model Results



| Metric | Result |

|---|---:|

| Best Model | XGBoost |

| Accuracy | 82.12% |

| Precision | 81.36% |

| Recall | 69.57% |

| F1 Score | 75.00% |

| ROC-AUC | 83.22% |



\## 7. MLflow Experiment Tracking



Start MLflow:



```bash

mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000 --workers 1

```



Open:



http://127.0.0.1:5000



MLflow tracks model parameters, evaluation metrics and model artifacts.



\## 8. DVC Data and Model Versioning



DVC is used to track:



\- Raw Titanic dataset

\- Processed training dataset

\- Processed testing dataset

\- Trained model

\- Model metadata



Check DVC status:



```bash

dvc status

```



The project uses local DVC cache storage. The raw dataset is also committed to Git so GitHub Actions can access it.



\## 9. Automated Testing



Run:



```bash

python -m pytest tests/ -v

```



The test suite validates dataset availability, target values, processed data and model loading.



\## 10. FastAPI Prediction Service



Start the API:



```bash

uvicorn src.api:app --reload

```



Endpoints:



| Method | Endpoint | Purpose |

|---|---|---|

| GET | / | API information |

| GET | /health | Model health check |

| POST | /predict | Passenger survival prediction |



Interactive API documentation:



http://127.0.0.1:8000/docs



\## 11. Data Drift Monitoring



Run:



```bash

python src/monitoring.py

```



The monitoring script compares the training dataset with the test dataset using Evidently AI.



Generated reports:



```text

reports/monitoring/

├── data\_drift\_report.html

└── data\_drift\_report.json

```



The test dataset is used as a demonstration current-data batch, not as continuous production monitoring.



\## 12. Docker Deployment



Build the Docker image:



```bash

docker build -t titanic-mlops-api .

```



Run the container:



```bash

docker run -d --name titanic-api -p 8000:8000 titanic-mlops-api

```



Check running containers:



```bash

docker ps

```



Check API health:



```bash

Invoke-RestMethod http://localhost:8000/health

```



Open API documentation:



http://localhost:8000/docs



Stop the container:



```bash

docker stop titanic-api

```



Remove the container:



```bash

docker rm titanic-api

```



\## 13. CI Automation



GitHub Actions automatically:



1\. Checks out the repository.

2\. Sets up Python.

3\. Installs dependencies.

4\. Executes the MLOps pipeline.

5\. Runs automated tests.



Workflow file:



`.github/workflows/ci.yml`



The workflow runs on pushes and pull requests targeting the master branch.



\## 14. Future Improvements



\- Cloud deployment using AWS or Azure

\- Continuous production data ingestion

\- Scheduled data drift monitoring

\- Prediction logging and feedback collection

\- Model performance monitoring

\- Automated model retraining

\- Model registry and deployment approval



\## 15. Author



\*\*Dandempalli Shiva\*\*



GitHub: https://github.com/Dandempallishiva




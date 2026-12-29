@'
# Heart Disease Prediction - End-to-End MLOps

API that predicts heart disease risk from 11 patient features.

**Live demo:** https://heart-disease-mlops-pcuh.onrender.com/docs

## Pipeline
Data -> scikit-learn Pipeline -> MLflow tracking -> FastAPI -> pytest -> GitHub Actions -> Docker -> Render

## Highlights
- Zero values in Cholesterol and RestingBP treated as missing and imputed
- Logistic Regression, Random Forest and Gradient Boosting compared with 5-fold ROC-AUC
- Input validation with Pydantic
- Tests run automatically on every push

## Run locally
    pip install -r requirements.txt -r requirements-train.txt
    python src/train.py
    uvicorn app.main:app --reload

## Data
Heart Failure Prediction dataset by fedesoriano (Kaggle)

*For learning purposes only, not for medical use.*
'@ | Set-Content README.md -Encoding ascii

git add README.md
git commit -m "Add README"
git push

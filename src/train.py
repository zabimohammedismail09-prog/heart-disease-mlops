import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("data/heart.csv")

# 0 is impossible for these, so treat it as missing
cols = ["Cholesterol", "RestingBP"]
print((df[cols] == 0).sum())
df[cols] = df[cols].replace(0, np.nan)

X = df.drop(columns="HeartDisease")
y = df["HeartDisease"]

cat_cols = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
num_cols = [c for c in X.columns if c not in cat_cols]

prep = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

models = {
    "logistic": LogisticRegression(max_iter=1000),
    "random_forest": RandomForestClassifier(random_state=42),
    "gradient_boosting": GradientBoostingClassifier(random_state=42),
}

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("heart-disease")

best_score, best_name, best_model = 0, None, None

for name, model in models.items():
    pipe = Pipeline([("prep", prep), ("model", model)])
    with mlflow.start_run(run_name=name):
        score = cross_val_score(pipe, X_train, y_train, cv=5, scoring="roc_auc").mean()
        mlflow.log_param("model", name)
        mlflow.log_metric("cv_roc_auc", score)
    print(name, round(score, 3))
    if score > best_score:
        best_score, best_name, best_model = score, name, pipe

best_model.fit(X_train, y_train)
pred = best_model.predict(X_test)
proba = best_model.predict_proba(X_test)[:, 1]

print("Best:", best_name)
print("Test ROC-AUC:", round(roc_auc_score(y_test, proba), 3))
print("Accuracy:", round(accuracy_score(y_test, pred), 3))
print("Recall:", round(recall_score(y_test, pred), 3))

joblib.dump(best_model, "model.pkl")
print("Saved model.pkl")
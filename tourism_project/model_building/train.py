import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import xgboost as xgb
import mlflow
import joblib
import os
import subprocess
from pyngrok import ngrok
from google.colab import userdata

try:
    # Securely retrieve the ngrok authtoken from Colab secrets
    NGROK_TOKEN = userdata.get("NGROK_TUNNEL_AUTHTOKEN")
    ngrok.set_auth_token(NGROK_TOKEN)
except Exception as e:
    print("Warning: NGROK_TUNNEL_AUTHTOKEN secret not found in Colab Secrets.")
    print("Please set NGROK_TUNNEL_AUTHTOKEN in the Secrets pane.")

# Start MLflow UI on port 5000
process = subprocess.Popen(["mlflow", "ui", "--port", "5000"])

# Create public tunnel
try:
    public_url = ngrok.connect(5000).public_url
    print("MLflow UI is available at:", public_url)
except Exception as tunnel_error:
    print("Failed to create ngrok tunnel. Error details:", tunnel_error)
    print("Ensure your NGROK_TUNNEL_AUTHTOKEN is valid and active.")

mlflow.set_tracking_uri(public_url)
mlflow.set_experiment("tourism-prediction")
print("Tracking URI:", mlflow.get_tracking_uri())

RAW_PATH = "tourism_project/data/tourism.csv"

# Load the raw dataset
df = pd.read_csv(RAW_PATH)

# 1) Clean Gender column: Map 'Fe Male' or 'Fe male' to 'Female'
if 'Gender' in df.columns:
    df['Gender'] = df['Gender'].replace({'Fe male': 'Female', 'Fe Male': 'Female'})

# 2) Clean MaritalStatus column: Merge 'Unmarried' with 'Single'
if 'MaritalStatus' in df.columns:
    df['MaritalStatus'] = df['MaritalStatus'].replace('Unmarried', 'Single')

# 3) Feature Engineering
# Family Size
if 'NumberOfPersonVisiting' in df.columns and 'NumberOfChildrenVisiting' in df.columns:
    num_person = df['NumberOfPersonVisiting'].fillna(0)
    num_children = df['NumberOfChildrenVisiting'].fillna(0)
    df['FamilySize'] = num_person + num_children

# Income Per Person
if 'MonthlyIncome' in df.columns and 'FamilySize' in df.columns:
    df['IncomePerPerson'] = df['MonthlyIncome'] / (df['FamilySize'] + 1)

# Interaction Density
if 'NumberOfFollowups' in df.columns and 'DurationOfPitch' in df.columns:
    num_followups = df['NumberOfFollowups'].fillna(0)
    duration_pitch = df['DurationOfPitch'].fillna(0)
    df['InteractionDensity'] = num_followups / (duration_pitch + 1)

# Drop CustomerID as it is a unique identifier
if 'CustomerID' in df.columns:
    df.drop(columns=["CustomerID"], inplace=True)

# Drop local index column if present
if 'Unnamed: 0' in df.columns:
    df.drop(columns=["Unnamed: 0"], inplace=True)

# Split features and target
if 'ProdTaken' in df.columns:
    X = df.drop(columns=['ProdTaken'])
    y = df['ProdTaken']
else:
    raise KeyError("Target column 'ProdTaken' not found in dataset")

# Automatically identify numeric and categorical columns
numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

print("Numerical Features:", numeric_features)
print("Categorical Features:", categorical_features)

# Create preprocessing pipelines for both numeric and categorical data
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# One-hot encode categorical features
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# Combine preprocessors into a ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)

# We perform train-test split directly on the raw features (X, y)
# This allows our Pipeline to handle preprocessing cleanly without leakage
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Define base XGBoost Classifier (since ProdTaken is binary classification)
xgb_model = xgb.XGBClassifier(random_state=42, n_jobs=-1, eval_metric='logloss')

# Hyperparameter grid (matching the estimator name in pipeline)
param_grid = {
    'xgbclassifier__n_estimators': [50, 100],
    'xgbclassifier__max_depth': [3, 5],
    'xgbclassifier__learning_rate': [0.01, 0.05],
    'xgbclassifier__subsample': [0.7, 0.8],
    'xgbclassifier__colsample_bytree': [0.7, 0.8]
}

# Pipeline linking preprocessor and classifier
model_pipeline = make_pipeline(preprocessor, xgb_model)

with mlflow.start_run():
    # Grid Search with cross-validation
    grid_search = GridSearchCV(model_pipeline, param_grid, cv=3, n_jobs=-1, scoring='f1')
    grid_search.fit(X_train, y_train)

    # Log nested runs for individual parameter configurations
    results = grid_search.cv_results_
    for i in range(len(results['params'])):
        param_set = results['params'][i]
        mean_score = results['mean_test_score'][i]

        with mlflow.start_run(nested=True):
            mlflow.log_params(param_set)
            mlflow.log_metric("mean_cv_f1", mean_score)

    # Log the best parameters in the parent run
    mlflow.log_params(grid_search.best_params_)
    best_model = grid_search.best_estimator_

    # Predictions
    y_pred_train = best_model.predict(X_train)
    y_pred_test = best_model.predict(X_test)
    
    # Predict probabilities for AUC-ROC calculation
    y_prob_train = best_model.predict_proba(X_train)[:, 1]
    y_prob_test = best_model.predict_proba(X_test)[:, 1]

    # Metrics calculation
    metrics = {
        "train_accuracy": accuracy_score(y_train, y_pred_train),
        "test_accuracy": accuracy_score(y_test, y_pred_test),
        "train_precision": precision_score(y_train, y_pred_train),
        "test_precision": precision_score(y_test, y_pred_test),
        "train_recall": recall_score(y_train, y_pred_train),
        "test_recall": recall_score(y_test, y_pred_test),
        "train_f1": f1_score(y_train, y_pred_train),
        "test_f1": f1_score(y_test, y_pred_test),
        "train_auc": roc_auc_score(y_train, y_prob_train),
        "test_auc": roc_auc_score(y_test, y_prob_test)
    }

    # Log parent metrics
    mlflow.log_metrics(metrics)
    # Save next to app.py so the Streamlit app can load it directly, and log
    # it as an MLflow artifact for traceability
    os.makedirs("tourism_project/deployment", exist_ok=True)
    model_path = "tourism_project/deployment/best_tourism_prediction_model_v1.joblib"
    joblib.dump(best_model, model_path)
    mlflow.log_artifact(model_path, artifact_path="model")
    
    print("=== Training Completed ===")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")


print(f"Model saved to {model_path}")

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

import joblib

DATA_PATH = r"C:\Users\samyu\OneDrive\projects\heart-disease-project\data\LLCP2024XPT\LLCP2024.XPT"

print("Loading CDC BRFSS 2024 dataset...")
df = pd.read_sas(DATA_PATH)

print("Dataset shape:", df.shape)
df['HEART_DISEASE'] = df['_MICHD'].map({1.0: 1, 2.0: 0})

print("Heart disease target created.")
print(df['HEART_DISEASE'].value_counts(dropna=False))
predictor_columns = [
    'GENHLTH',
    'PHYSHLTH',
    'MENTHLTH',
    'EXERANY2',
    'DIABETE4',
    'CHCKDNY2',
    'ASTHMA3',
    'CVDSTRK3',
    'SEXVAR',
    '_AGEG5YR',
    '_BMI5',
    '_SMOKER3',
    'EDUCA',
    'INCOME3'
]

print("Predictor columns selected.")
print(predictor_columns)
model_data = df[predictor_columns + ['HEART_DISEASE']].copy()

model_data = model_data.dropna(subset=['HEART_DISEASE'])

print("Modeling dataset shape:", model_data.shape)

clean_data = model_data.copy()

special_7_9 = [
    'GENHLTH',
    'EXERANY2',
    'DIABETE4',
    'CHCKDNY2',
    'ASTHMA3',
    'CVDSTRK3'
]

for column in special_7_9:
    clean_data[column] = clean_data[column].replace([7, 9], np.nan)

for column in ['PHYSHLTH', 'MENTHLTH']:
    clean_data[column] = clean_data[column].replace({
        88: 0,
        77: np.nan,
        99: np.nan
    })

clean_data['_SMOKER3'] = clean_data['_SMOKER3'].replace(9, np.nan)
clean_data['EDUCA'] = clean_data['EDUCA'].replace(9, np.nan)
clean_data['INCOME3'] = clean_data['INCOME3'].replace([77, 99], np.nan)

print("Data cleaning completed.")
print("Clean data shape:", clean_data.shape)

X_final = clean_data[predictor_columns].copy()
y_final = clean_data['HEART_DISEASE'].copy()

X_train_final, X_test_final, y_train_final, y_test_final = train_test_split(
    X_final,
    y_final,
    test_size=0.20,
    random_state=42,
    stratify=y_final
)

print("Training data shape:", X_train_final.shape)
print("Testing data shape:", X_test_final.shape)

numeric_features = [
    'PHYSHLTH',
    'MENTHLTH',
    '_BMI5',
    'INCOME3',
    'EDUCA',
    '_AGEG5YR'
]

categorical_features = [
    'GENHLTH',
    'EXERANY2',
    'DIABETE4',
    'CHCKDNY2',
    'ASTHMA3',
    'CVDSTRK3',
    'SEXVAR',
    '_SMOKER3'
]

numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

print("Preprocessing pipeline created.")

final_logistic = Pipeline([
    ('preprocessor', preprocessor),
    ('model', LogisticRegression(
        max_iter=2000,
        class_weight='balanced',
        random_state=42
    ))
])

final_tree = Pipeline([
    ('preprocessor', preprocessor),
    ('model', DecisionTreeClassifier(
        max_depth=10,
        class_weight='balanced',
        random_state=42
    ))
])

final_rf = Pipeline([
    ('preprocessor', preprocessor),
    ('model', RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    ))
])

print("Three models created.")

print("Training Logistic Regression...")
final_logistic.fit(X_train_final, y_train_final)

print("Training Decision Tree...")
final_tree.fit(X_train_final, y_train_final)

print("Training Random Forest...")
final_rf.fit(X_train_final, y_train_final)

print("All three models trained successfully.")
models = {
    'Logistic Regression': final_logistic,
    'Decision Tree': final_tree,
    'Random Forest': final_rf
}

results = []

for name, model in models.items():
    y_pred = model.predict(X_test_final)
    y_prob = model.predict_proba(X_test_final)[:, 1]

    results.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test_final, y_pred),
        'Precision': precision_score(y_test_final, y_pred),
        'Recall': recall_score(y_test_final, y_pred),
        'F1 Score': f1_score(y_test_final, y_pred),
        'ROC-AUC': roc_auc_score(y_test_final, y_prob)
    })

results_df = pd.DataFrame(results)

print("\nModel Performance:")
print(results_df.round(4))

joblib.dump(
    final_logistic,
    r"C:\Users\samyu\OneDrive\projects\heart-disease-project\models\heart_disease_model.pkl"
)

print("Final Logistic Regression model saved successfully.")
results_df.to_csv(
    r"C:\Users\samyu\OneDrive\projects\heart-disease-project\models\model_results.csv",
    index=False
)

print("Model results saved successfully.")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

# Fix TotalCharges — it's imported as object due to spaces
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

# Check nulls and shape
print(df.isnull().sum())
print(df.shape)

# Churn distribution
df['Churn'].value_counts(normalize=True).plot(kind='bar', color=['steelblue','tomato'])
plt.title('Churn distribution')
plt.ylabel('Proportion')
plt.show()

# Monthly charges by churn
sns.boxplot(x='Churn', y='MonthlyCharges', data=df)
plt.title('Monthly charges vs Churn')
plt.show()

# Heatmap of correlations (numeric columns only)
num_df = df.select_dtypes(include=np.number)
sns.heatmap(num_df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation heatmap')
plt.show()

# Churn rate by contract
df.groupby('Contract')['Churn'].apply(
    lambda x: (x=='Yes').mean()*100
).plot(kind='bar', color='coral')
plt.title('Churn rate by contract type')
plt.ylabel('Churn %')
plt.show()

from sklearn.preprocessing import LabelEncoder, StandardScaler

df_model = df.copy()

# Encode binary columns
binary_cols = ['gender','Partner','Dependents','PhoneService',
               'PaperlessBilling','Churn']
for col in binary_cols:
    df_model[col] = (df_model[col] == 'Yes').astype(int)
# gender: Female=0, Male=1
df_model['gender'] = (df_model['gender'] == 'Male').astype(int)

# One-hot encode multi-class categoricals
multi_cols = ['MultipleLines','InternetService','OnlineSecurity',
              'OnlineBackup','DeviceProtection','TechSupport',
              'StreamingTV','StreamingMovies','Contract','PaymentMethod']
df_model = pd.get_dummies(df_model, columns=multi_cols, drop_first=True)

# Tenure band feature
df_model['tenure_band'] = pd.cut(
    df['tenure'],
    bins=[-1,12,24,48,72],
    labels=[1,2,3,4]
).astype(int)

# Interaction feature: monthly charges × tenure
df_model['charges_x_tenure'] = df_model['MonthlyCharges'] * df_model['tenure']

# Drop customerID
df_model.drop('customerID', axis=1, inplace=True)

# Scale numerics
scaler = StandardScaler()
num_feats = ['tenure','MonthlyCharges','TotalCharges','charges_x_tenure']
df_model[num_feats] = scaler.fit_transform(df_model[num_feats])

print(df_model.shape)
df_model = df_model.dropna()

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

X = df_model.drop('Churn', axis=1)
y = df_model['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 1. Logistic Regression (baseline)
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)

# 2. Random Forest
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)

# 3. XGBoost (your hero model)
xgb = XGBClassifier(
    n_estimators=200, max_depth=4, learning_rate=0.05,
    use_label_encoder=False, eval_metric='logloss', random_state=42)
xgb.fit(X_train, y_train)

from sklearn.metrics import (classification_report, roc_auc_score,
                             RocCurveDisplay, ConfusionMatrixDisplay)
import shap

for name, model in [('Logistic Regression', lr),
                    ('Random Forest', rf),
                    ('XGBoost', xgb)]:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:,1]
    print(f"\n=== {name} ===")
    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

# ROC curve comparison
fig, ax = plt.subplots(figsize=(7,5))
for name, model in [('LR', lr), ('RF', rf), ('XGB', xgb)]:
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name)
ax.set_title('ROC Curve — All Models')
plt.show()

# SHAP for XGBoost (explainability — gold for interviews)
explainer = shap.TreeExplainer(xgb)
shap_values = explainer.shap_values(X_test)
shap.summary_plot(shap_values, X_test, plot_type='bar', max_display=15)
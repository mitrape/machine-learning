import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from imblearn.over_sampling import SMOTE
from pandas.api.types import is_numeric_dtype
import seaborn as sns
import matplotlib.pyplot as plt

train_df = pd.read_csv('train_data.csv')
test_df = pd.read_csv('test_data.csv')

train_df = train_df.drop_duplicates()

for col in train_df.columns:
    if is_numeric_dtype(train_df[col]):
        median_val = train_df[col].median()
        train_df[col] = train_df[col].fillna(median_val)
        if col in test_df.columns:
            test_df[col] = test_df[col].fillna(median_val)
    else:
        mode_val = train_df[col].mode()[0]
        train_df[col] = train_df[col].fillna(mode_val)
        if col in test_df.columns:
            test_df[col] = test_df[col].fillna(mode_val)

X = train_df.drop('Manufacturer', axis=1)
y = train_df['Manufacturer']

le_target = LabelEncoder()
y_encoded = le_target.fit_transform(y)

categorical_cols = X.select_dtypes(include=['object', 'string', 'category']).columns

label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    combined_data = pd.concat([X[col], test_df[col]], axis=0).astype(str)
    le.fit(combined_data)
    X[col] = le.transform(X[col].astype(str))
    test_df[col] = le.transform(test_df[col].astype(str))
    label_encoders[col] = le

target_encoder = LabelEncoder()
y = target_encoder.fit_transform(y)

numeric_cols = X.select_dtypes(include=[np.number]).columns
Q1 = X[numeric_cols].quantile(0.25)
Q3 = X[numeric_cols].quantile(0.75)
IQR = Q3 - Q1
condition = ~((X[numeric_cols] < (Q1 - 1.5 * IQR)) | (X[numeric_cols] > (Q3 + 1.5 * IQR))).any(axis=1)
X = X[condition]
y = y[condition]

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

X_train, X_val, y_train, y_val = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
test_X_scaled = scaler.transform(test_df)

print("Decision Tree tuning")

dt_params = {
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10]
}

dt_grid = GridSearchCV(DecisionTreeClassifier(random_state=42), dt_params, cv=3, n_jobs=-1)
dt_grid.fit(X_train, y_train)
best_dt_model = dt_grid.best_estimator_

dt_preds = best_dt_model.predict(X_val)

print("Best DT params:", dt_grid.best_params_)
print("DT accuracy:", accuracy_score(y_val, dt_preds))
print("DT report:")
print(classification_report(y_val, dt_preds, target_names=target_encoder.classes_))

cm_dt = confusion_matrix(y_val, dt_preds)

print("DT confusion matrix:")
print(cm_dt)

plt.figure(figsize=(8, 6))
sns.heatmap(cm_dt, annot=True, fmt='d', cmap='Blues', xticklabels=target_encoder.classes_, yticklabels=target_encoder.classes_)
plt.title('Decision Tree Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

print("SVM tuning")

svm_params = {
    'C': [0.1, 1, 10],
    'kernel': ['rbf', 'linear']
}

svm_grid = GridSearchCV(SVC(random_state=42), svm_params, cv=3, n_jobs=-1)
svm_grid.fit(X_train, y_train)
best_svm_model = svm_grid.best_estimator_

svm_preds = best_svm_model.predict(X_val)

print("Best SVM params:", svm_grid.best_params_)
print("SVM accuracy:", accuracy_score(y_val, svm_preds))
print("SVM report:")
print(classification_report(y_val, svm_preds, target_names=target_encoder.classes_))

cm_svm = confusion_matrix(y_val, svm_preds)

print("SVM confusion matrix:")
print(cm_svm)

plt.figure(figsize=(8, 6))
sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Greens', xticklabels=target_encoder.classes_, yticklabels=target_encoder.classes_)
plt.title('SVM Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

print("Start prediction on test data")

dt_test_preds = best_dt_model.predict(test_X_scaled)
dt_decoded_labels = target_encoder.inverse_transform(dt_test_preds)

df_dt = pd.DataFrame({'Predicted_Brand': dt_decoded_labels})
df_dt.to_csv('DT_label.csv', index=False)

print("DT file saved")

svm_test_preds = best_svm_model.predict(test_X_scaled)
svm_decoded_labels = target_encoder.inverse_transform(svm_test_preds)

df_svm = pd.DataFrame({'Predicted_Brand': svm_decoded_labels})
df_svm.to_csv('SVM_label.csv', index=False)

print("SVM file saved")

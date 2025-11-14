import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier

wine = load_wine()
df = pd.DataFrame(wine.data, columns=wine.feature_names)
df['target'] = wine.target

print("Перші рядки датасету:\n", df.head(), "\n")
print("Інформація про дані:\n")
print(df.info(), "\n")
print("Описова статистика:\n", df.describe(), "\n")
print("Кількість класів:", df['target'].nunique())

plt.figure(figsize=(6,4))
sns.countplot(x='target', data=df, palette='viridis')
plt.title("Розподіл класів (типів вина)")
plt.show()

plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), cmap='coolwarm', annot=False)
plt.title("Кореляційна матриця ознак")
plt.show()

X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train_scaled, y_train)

y_pred = log_reg.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)

print(f"Точність логістичної регресії: {acc:.3f}\n")
print("Матриця плутанини:\n", confusion_matrix(y_test, y_pred), "\n")
print("Звіт класифікації:\n", classification_report(y_test, y_pred))

plt.figure(figsize=(6,4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='crest')
plt.title("Матриця плутанини (Logistic Regression)")
plt.xlabel("Прогноз")
plt.ylabel("Реальне значення")
plt.show()

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train_scaled, y_train)
y_pred_rf = rf.predict(X_test_scaled)

acc_rf = accuracy_score(y_test, y_pred_rf)
print(f"Точність Random Forest: {acc_rf:.3f}\n")

importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(10,6))
importances.head(10).plot(kind='barh', color='teal')
plt.title("10 найважливіших ознак (Random Forest)")
plt.xlabel("Важливість")
plt.gca().invert_yaxis()
plt.show()

print("Висновок:")
print(f"- Модель логістичної регресії показала точність {acc:.2f}")
print(f"- Random Forest показав точність {acc_rf:.2f}")
print("Отже, Random Forest працює трохи краще, але обидві моделі добре класифікують вина за хімічним складом.")

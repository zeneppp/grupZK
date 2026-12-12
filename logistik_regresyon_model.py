from veri import (
    X_train_hazir,
    X_val_hazir,
    y_train,
    y_val
)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

model = LogisticRegression(random_state=42)

model.fit(X_train_hazir, y_train)

y_val_tahmin = model.predict(X_val_hazir)

print("Accuracy:", accuracy_score(y_val, y_val_tahmin))
print(classification_report(y_val, y_val_tahmin))
print("Confusion matrix (satırlar: gerçek, sütunlar: tahmin):")
print(confusion_matrix(y_val, y_val_tahmin, labels=[0, 1]))
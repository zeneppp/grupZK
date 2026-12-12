from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import pandas as pd
from sklearn.model_selection import train_test_split

csv_path = Path(__file__).parent / "eCommerce-dataset.csv"
df = pd.read_csv(csv_path)

X = df.drop(columns=["Churned"])
y = df["Churned"]

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)   
sayisal_sutunlar = X_train.select_dtypes(include="number").columns
kategorik_sutunlar = X_train.select_dtypes(include=["object", "category"]).columns

sayisal_islem = Pipeline([
    ("eksik_doldur", SimpleImputer(strategy="median")),
    ("olcekle", StandardScaler()),
])

kategorik_islem = Pipeline([
    ("eksik_doldur", SimpleImputer(strategy="most_frequent")),
    ("kodla", OneHotEncoder(handle_unknown="ignore")),
])

on_isleme = ColumnTransformer([
    ("sayisal", sayisal_islem, sayisal_sutunlar),
    ("kategorik", kategorik_islem, kategorik_sutunlar),
])

X_train_hazir = on_isleme.fit_transform(X_train)
X_val_hazir = on_isleme.transform(X_val)
X_test_hazir = on_isleme.transform(X_test)

print("Hazır eğitim verisi:", X_train_hazir.shape)
print("Hazır doğrulama verisi:", X_val_hazir.shape)
print("Hazır test verisi:", X_test_hazir.shape)
print("Eğitim:", X_train.shape, "Doğrulama:", X_val.shape, "Test:", X_test.shape)
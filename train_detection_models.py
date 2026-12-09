import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


DATA_PATH = "processed_data/cleaned_Tuesday-WorkingHours.pcap_ISCX.csv" 
LABEL_COL = "Label"  


BENIGN_VALUE = "BENIGN"


DROP_COLS = []

# --- بداية خطوات التدريب ---
df = pd.read_csv(DATA_PATH)

# تجهيز متغير الهدف y (0 للطبيعي، 1 لأي هجوم)
if df[LABEL_COL].dtype == "object":
  y = (
      df[LABEL_COL].astype(str).str.strip().str.upper()
      != BENIGN_VALUE.strip().upper()
  ).astype(int)
else:
  y = df[LABEL_COL]

# فصل المميزات X وحذف عمود النتيجة وأي أعمدة زائدة
cols_to_drop = [LABEL_COL] + [c for c in DROP_COLS if c in df.columns]
X = df.drop(columns=cols_to_drop)

# تقسيم البيانات (80% تدريب، 20% اختبار)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 1. تدريب Decision Tree
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
dt_preds = dt_model.predict(X_test)
print("=== Decision Tree Detection Results ===")
print("Accuracy:", accuracy_score(y_test, dt_preds))
print(confusion_matrix(y_test, dt_preds))
print(classification_report(y_test, dt_preds))

# 2. تدريب Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)
print("=== Random Forest Detection Results ===")
print("Accuracy:", accuracy_score(y_test, rf_preds))
print(confusion_matrix(y_test, rf_preds))
print(classification_report(y_test, rf_preds))

# حفظ الموديلات للاستخدام لاحقاً
joblib.dump(dt_model, "dt_detection_model.joblib")
joblib.dump(rf_model, "rf_detection_model.joblib")
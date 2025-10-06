import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

# =============================
# 1. Load dataset
# =============================
data = pd.read_csv("earthquick prediction data ML.csv")
print("\n✅ Dataset loaded successfully!")
print(data.head())

# =============================
# 2. Encode target (alert color)
# =============================
le = LabelEncoder()
data['alert_encoded'] = le.fit_transform(data['alert'])

# Create binary target column (Danger = 1, Safe = 0)
data['binary_alert'] = data['alert'].apply(lambda x: 1 if x in ['yellow', 'red'] else 0)

# =============================
# 3. Prepare features
# =============================
X = data.drop(['alert', 'alert_encoded', 'binary_alert'], axis=1)
y_multi = data['alert_encoded']      # Multi-class target
y_binary = data['binary_alert']      # Binary target

# Split data
X_train, X_test, y_train_multi, y_test_multi = train_test_split(X, y_multi, test_size=0.2, random_state=42)
X_train_bin, X_test_bin, y_train_bin, y_test_bin = train_test_split(X, y_binary, test_size=0.2, random_state=42)

# =============================
# 4. Scale features
# =============================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
X_train_bin = scaler.fit_transform(X_train_bin)
X_test_bin = scaler.transform(X_test_bin)

# =============================
# 5. Train Multi-class Model
# =============================
multi_model = RandomForestClassifier(random_state=42)
multi_model.fit(X_train, y_train_multi)
y_pred_multi = multi_model.predict(X_test)

print("\n🎯 Multi-class Model Results (Alert Colors)")
print("Accuracy:", accuracy_score(y_test_multi, y_pred_multi))
print("Confusion Matrix:\n", confusion_matrix(y_test_multi, y_pred_multi))
print("Classification Report:\n", classification_report(y_test_multi, y_pred_multi))

# Save multi-class model
joblib.dump(multi_model, "alert_model.pkl")

# =============================
# 6. Train Binary Model
# =============================
binary_model = RandomForestClassifier(random_state=42)
binary_model.fit(X_train_bin, y_train_bin)
y_pred_bin = binary_model.predict(X_test_bin)

print("\n⚠️ Binary Model Results (Danger vs Safe)")
print("Accuracy:", accuracy_score(y_test_bin, y_pred_bin))
print("Confusion Matrix:\n", confusion_matrix(y_test_bin, y_pred_bin))
print("Classification Report:\n", classification_report(y_test_bin, y_pred_bin))

# Save binary model
joblib.dump(binary_model, "binary_model.pkl")

print("\n💾 Both models saved successfully as 'alert_model.pkl' and 'binary_model.pkl'!")

# =============================
# 7. Example Prediction
# =============================
sample = np.array([[6.5, 25, 4, 5, 50]])  # Example input [magnitude, depth, cdi, mmi, sig]
sample_scaled = scaler.transform(sample)

multi_pred = le.inverse_transform(multi_model.predict(sample_scaled))
binary_pred = binary_model.predict(sample_scaled)

print("\n🔍 Example Prediction:")
print("Predicted Alert Color:", multi_pred[0])
print("Predicted Safety Status:", "Danger" if binary_pred[0] == 1 else "Safe")

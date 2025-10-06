import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

# Load your models
multi_model = joblib.load("alert_model.pkl")
binary_model = joblib.load("binary_model.pkl")

# Example input (you can change values):
# [magnitude, depth, cdi, mmi, sig]
sample = pd.DataFrame([[7.1, 40, 6, 6, 80]], 
                      columns=['magnitude', 'depth', 'cdi', 'mmi', 'sig'])

# Recreate the same scaler you used before
scaler = StandardScaler()
sample_scaled = scaler.fit_transform(sample)

# Make predictions
multi_pred = multi_model.predict(sample_scaled)
binary_pred = binary_model.predict(sample_scaled)

print("Predicted Alert Color:", multi_pred[0])
print("Predicted Safety Status:", "Danger" if binary_pred[0] == 1 else "Safe")

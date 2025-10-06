# 🌍 Earthquake Prediction using Machine Learning

This project uses **Machine Learning (Random Forest)** to predict the **alert level** and **safety status** of earthquakes based on seismic features such as magnitude, depth, and intensity indicators.

---

## 🚀 Features
- Predicts **Alert Color** (`green`, `yellow`, `red`)
- Predicts **Safety Status** (`Safe` / `Danger`)
- Uses **Random Forest Classifier** for high accuracy
- Includes scripts for **model training** and **model testing**
- Option to build a **Streamlit web app** for interactive use

---

## 🧠 How It Works
1. Dataset: `earthquick prediction data ML.csv`  
   Columns: `magnitude`, `depth`, `cdi`, `mmi`, `sig`, `alert`
2. Preprocessing:
   - Encodes alert colors (`green`, `yellow`, `red`)
   - Creates binary safety label (`Safe` = 0, `Danger` = 1)
3. Training:
   - **Multi-class Model** → Predicts alert color
   - **Binary Model** → Predicts safety level
4. Evaluation:
   - Accuracy:  
     - Multi-class: ~91%  
     - Binary: ~96%

---

## 🧩 Files in this Project
| File | Description |
|------|--------------|
| `earthquake_prediction.py` | Trains both models (multi-class & binary) |
| `alert_model.pkl` | Saved model for alert color prediction |
| `binary_model.pkl` | Saved model for danger/safe prediction |
| `test_model.py` | Example script to load models and test predictions |
| `earthquick prediction data ML.csv` | Dataset used for training |

---


<img width="1912" height="1021" alt="earthquick" src="https://github.com/user-attachments/assets/c56b8886-46c8-4b6e-91ef-e7401a751098" />


🧰 Tech Stack
Python 3.10+
pandas, numpy
scikit-learn
matplotlib, seaborn
joblib

## 💾 How to Run
### 1️⃣ Install dependencies
```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn joblib




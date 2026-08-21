"""
train_model.py — predicting diabetes progression from patient health metrics.

Real dataset (sklearn's built-in diabetes dataset): 442 real patients,
10 baseline health measurements each, and a real target: a quantitative
measure of how much their disease progressed one year later.

Pipeline: load data -> train/test split -> train -> evaluate -> plot.
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# ---- Load real data ----
data = load_diabetes(as_frame=True)
X = data.data      # 10 columns: age, sex, bmi, bp, and 6 blood serum measurements
y = data.target     # disease progression score (real measurement, 1 year later)

print(f"Dataset: {X.shape[0]} real patients, {X.shape[1]} features each")
print("\nFeatures:", list(X.columns))
print("\nFirst 5 patients:")
print(X.head())

# ---- Train/test split (same reasoning as before: never evaluate on training data) ----
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---- Train ----
model = LinearRegression()
model.fit(X_train, y_train)

# Which features matter most? Bigger coefficient (ignoring sign) = bigger influence
coefficients = pd.Series(model.coef_, index=X.columns).sort_values(key=abs, ascending=False)
print("\nMost influential features (largest impact on prediction):")
print(coefficients.head(3))

# ---- Evaluate on the hidden test set ----
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print(f"\nMean Absolute Error: {mae:.1f}")
print(f"R² score: {r2:.2f}")

# ---- Plot: predicted vs actual ----
# With 10 input features we can't draw a simple line like before, so instead
# we plot "what the model predicted" against "what actually happened".
# A perfect model would put every point exactly on the diagonal line.
plt.figure(figsize=(7, 6))
plt.scatter(y_test, predictions, alpha=0.7, color="#2563eb", edgecolor="white", s=60)
lims = [min(y_test.min(), predictions.min()), max(y_test.max(), predictions.max())]
plt.plot(lims, lims, "--", color="#999", label="Perfect prediction")
plt.xlabel("Actual disease progression")
plt.ylabel("Predicted disease progression")
plt.title(f"Predicted vs Actual  (R² = {r2:.2f}, MAE = {mae:.1f})")
plt.legend()
plt.tight_layout()
plt.savefig("prediction_plot.png", dpi=150)
print("\nSaved plot to prediction_plot.png")

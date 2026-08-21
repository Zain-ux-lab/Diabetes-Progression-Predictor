# Diabetes Progression Predictor

A linear regression model that predicts diabetes disease progression using real patient health data.

## What it does

Uses 10 baseline health measurements (age, sex, BMI, blood pressure, and 6 blood serum measurements) from 442 real diabetes patients to predict a quantitative measure of how much their disease progressed one year later.

## Dataset

Real, publicly available medical data (scikit-learn's built-in diabetes dataset) — 442 patients, 10 features each.

## Results

- **R² = 0.45** — the model explains 45% of the variation in disease progression from these features alone
- **MAE = 42.8** — predictions are off by ~43 points on average

The most influential features (by regression coefficient) were **s1** (total serum cholesterol), **s5** (a blood serum measurement), and **BMI**.

![Predicted vs Actual](prediction_plot.png)

The dashed line represents a perfect prediction. Points are honestly scattered rather than tightly clustered — real biological data is noisy, and this is a realistic, non-inflated result rather than an artificially clean one.

## How it works

1. **Load data** — real measurements from 442 patients (`sklearn.datasets.load_diabetes`)
2. **Train/test split** — 80% of patients used to train, 20% held back to fairly evaluate on unseen data
3. **Train** — `LinearRegression` finds the best-fit relationship between the 10 features and the target
4. **Evaluate** — measured with R² and Mean Absolute Error on the held-out test patients
5. **Visualize** — scatter plot of predicted vs. actual values

## Run it yourself

```bash
pip install pandas scikit-learn matplotlib
python3 train_model.py
```

## What I'd improve next

- Try non-linear models (e.g. Random Forest) to see if they capture more of the pattern
- Feature engineering / interaction terms between features
- Cross-validation instead of a single train/test split, for a more robust performance estimate

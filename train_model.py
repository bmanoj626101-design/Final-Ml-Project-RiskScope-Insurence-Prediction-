"""
RiskScope Model Training Pipeline
----------------------------------
1. Load data
2. Preprocess (encode categoricals, scale numerics) via a single sklearn Pipeline
3. Compare Linear Regression, Ridge, Random Forest, Gradient Boosting, XGBoost
   using 5-Fold Cross-Validation (R2, RMSE, MAE)
4. Pick the best model, retrain on full training data
5. Evaluate on held-out test set
6. Save the FULL pipeline (preprocessing + model) as a single .pkl
"""
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor

RANDOM_STATE = 42

df = pd.read_csv("/home/claude/riskscope/insurance_data.csv")

X = df.drop(columns=["charges"])
y = df["charges"]

numeric_features = ["age", "bmi", "children", "annual_income", "hospital_visits_last_year"]
categorical_features = ["sex", "smoker", "region", "exercise_frequency",
                         "pre_existing_condition", "alcohol_consumption"]

preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_features),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)

models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0, random_state=RANDOM_STATE),
    "Random Forest": RandomForestRegressor(n_estimators=300, max_depth=8, random_state=RANDOM_STATE, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=RANDOM_STATE),
    "XGBoost": XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.9,
                             colsample_bytree=0.9, random_state=RANDOM_STATE, verbosity=0),
}

kfold = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scoring = {"r2": "r2", "neg_rmse": "neg_root_mean_squared_error", "neg_mae": "neg_mean_absolute_error"}

results = []
fitted_pipelines = {}

print("=" * 70)
print("5-FOLD CROSS-VALIDATION RESULTS (on training data)")
print("=" * 70)

for name, model in models.items():
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    cv_res = cross_validate(pipe, X_train, y_train, cv=kfold, scoring=scoring, n_jobs=-1)

    r2_mean, r2_std = cv_res["test_r2"].mean(), cv_res["test_r2"].std()
    rmse_mean = -cv_res["test_neg_rmse"].mean()
    mae_mean = -cv_res["test_neg_mae"].mean()

    results.append({
        "Model": name,
        "CV R2 (mean)": round(r2_mean, 4),
        "CV R2 (std)": round(r2_std, 4),
        "CV RMSE (mean)": round(rmse_mean, 2),
        "CV MAE (mean)": round(mae_mean, 2),
    })
    fitted_pipelines[name] = pipe
    print(f"{name:20s} | R2: {r2_mean:.4f} (+/-{r2_std:.4f}) | RMSE: {rmse_mean:,.2f} | MAE: {mae_mean:,.2f}")

results_df = pd.DataFrame(results).sort_values("CV R2 (mean)", ascending=False).reset_index(drop=True)
print("\nRanked results:\n", results_df)

best_model_name = results_df.iloc[0]["Model"]
print(f"\nBest model by CV R2: {best_model_name}")

# Retrain best model's pipeline on the FULL training set, evaluate on untouched test set
best_pipe = fitted_pipelines[best_model_name]
best_pipe.fit(X_train, y_train)

y_pred = best_pipe.predict(X_test)
test_r2 = r2_score(y_test, y_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
test_mae = mean_absolute_error(y_test, y_pred)

print("\n" + "=" * 70)
print(f"HELD-OUT TEST SET PERFORMANCE ({best_model_name})")
print("=" * 70)
print(f"R2:   {test_r2:.4f}")
print(f"RMSE: {test_rmse:,.2f}")
print(f"MAE:  {test_mae:,.2f}")

joblib.dump(best_pipe, "/home/claude/riskscope/riskscope_model.pkl")
results_df.to_csv("/home/claude/riskscope/cv_results.csv", index=False)
print("\nSaved: riskscope_model.pkl, cv_results.csv")

"""
تدريب موديل صحيح لتوقع أسعار المنازل - بيانات Boston Housing
لا يوجد data leakage: العمود medv (السعر) مستبعد تمامًا من X.
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

df = pd.read_csv("boston.csv")

TARGET = "medv"
FEATURES = [c for c in df.columns if c != TARGET]  # كل الأعمدة عدا السعر

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

candidates = {
    "RandomForest": RandomForestRegressor(
        n_estimators=400, max_depth=None, min_samples_leaf=2,
        random_state=42, n_jobs=-1
    ),
    "GradientBoosting": GradientBoostingRegressor(
        n_estimators=400, learning_rate=0.05, max_depth=3, random_state=42
    ),
}

best_name, best_model, best_r2 = None, None, -np.inf
report = {}
for name, model in candidates.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    r2 = r2_score(y_test, pred)
    mae = mean_absolute_error(y_test, pred)
    rmse = mean_squared_error(y_test, pred) ** 0.5
    report[name] = {"r2": r2, "mae": mae, "rmse": rmse}
    print(f"{name}: R2={r2:.4f}  MAE={mae:.3f}  RMSE={rmse:.3f}")
    if r2 > best_r2:
        best_name, best_model, best_r2 = name, model, r2

print(f"\nBest model: {best_name} (R2={best_r2:.4f})")

# إعادة تدريب أفضل موديل على كل البيانات عشان الاستخدام الفعلي يكون أدق
best_model.fit(X, y)

joblib.dump(best_model, "model.pkl")

# نحفظ ترتيب الفيتشرز + قيم افتراضية (median) لأي حقل مش هيظهر للمستخدم مباشرة
defaults = X.median().to_dict()
feature_importance = dict(zip(FEATURES, getattr(best_model, "feature_importances_", [0]*len(FEATURES))))

meta = {
    "features": FEATURES,
    "target": TARGET,
    "defaults": defaults,
    "model_name": best_name,
    "metrics": report[best_name],
    "feature_importance": {k: float(v) for k, v in feature_importance.items()},
    "price_unit_note": "medv بالآلاف دولار (وحدة الداتاسيت الأصلية) - هنعرضها كسعر تقديري",
}
with open("meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

print("\nSaved model.pkl and meta.json")
print(json.dumps(meta["metrics"], indent=2))

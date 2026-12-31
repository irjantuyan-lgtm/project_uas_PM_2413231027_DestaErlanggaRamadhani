import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

with open("config.json", "r") as f:
    cfg = json.load(f)

SEED = cfg["seed"]
df = pd.read_csv(cfg["dataset_file"], on_bad_lines="skip", low_memory=False)
df = df.drop_duplicates().dropna(subset=[cfg["target_col"]]).copy()
df = df.drop(columns=[c for c in cfg["drop_cols"] if c in df.columns])

for col in cfg["numeric_fix_cols"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

X = df.drop(columns=[cfg["target_col"]])
y = df[cfg["target_col"]]

le = LabelEncoder()
y_enc = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=cfg["test_size"], random_state=SEED, stratify=y_enc
)

num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

preprocessor = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False))]), cat_cols)
])

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

dt_grid = GridSearchCV(
    Pipeline([("prep", preprocessor), ("clf", DecisionTreeClassifier(random_state=SEED))]),
    param_grid={"clf__max_depth": [6, 10, None], "clf__min_samples_leaf": [1, 3]},
    cv=cv, scoring="f1_macro"
).fit(X_train, y_train)

gb_grid = GridSearchCV(
    Pipeline([("prep", preprocessor), ("clf", GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, subsample=0.8, random_state=SEED))]),
    param_grid={"clf__max_depth": [3, 5]},
    cv=cv, scoring="f1_macro"
).fit(X_train, y_train)

for name, model in [("Decision Tree (UTS)", dt_grid.best_estimator_), ("Gradient Boosting (UAS)", gb_grid.best_estimator_)]:
    pred = model.predict(X_test)
    print(f"{name} -> Acc: {accuracy_score(y_test, pred):.4f} | F1-Macro: {f1_score(y_test, pred, average='macro'):.4f} | Errors: {(y_test != pred).sum()}")

print("\nClassification Report (Gradient Boosting):")
print(classification_report(y_test, gb_grid.best_estimator_.predict(X_test), target_names=le.classes_, digits=4))

joblib.dump({
    "pipeline": gb_grid.best_estimator_,
    "baseline_pipeline": dt_grid.best_estimator_,
    "label_encoder": le,
    "feature_columns": X.columns.tolist(),
    "seed": SEED
}, cfg["model_output"])
print(f"Model & preprocessing tersimpan di: {cfg['model_output']}")

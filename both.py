import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

# ================== 0. 基本設定 ==================
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ================== 1. 讀取資料 ==================
# Excel 放在跟這支 .py 同一個資料夾時，改這個檔名就好
EXCEL_FILE_NAME = "Worksheet in Case Study question 2.xlsx"

# 若想用絕對路徑就改這一行，並把下面的 file_path = EXCEL_FULL_PATH 解開
# EXCEL_FULL_PATH = r"C:\Users\hansl\Desktop\金融大數據\Worksheet in Case Study question 2.xlsx"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(BASE_DIR, EXCEL_FILE_NAME)
# 若用絕對路徑就改成：
# file_path = EXCEL_FULL_PATH

print("Loading:", file_path)
if not os.path.exists(file_path):
    raise FileNotFoundError(f"找不到檔案：{file_path}")

# 若這裡噴 openpyxl 錯誤，要先：pip install openpyxl
df = pd.read_excel(file_path, engine="openpyxl")
print("Initial shape:", df.shape)
print("Columns:", df.columns.tolist())

# ================== 2. 處理目標欄位 ==================
target_col = "fraud_reported"

df[target_col] = (
    df[target_col]
    .astype(str)
    .str.strip()
    .str.upper()
    .map({"Y": 1, "YES": 1, "1": 1, "N": 0, "NO": 0, "0": 0})
)
df[target_col] = df[target_col].fillna(0).astype(int)

print("\nTarget value counts:")
print(df[target_col].value_counts())

# ================== 3. 日期欄位拆成年月日 ==================
for col in ["policy_bind_date", "incident_date"]:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")
        df[col + "_year"] = df[col].dt.year
        df[col + "_month"] = df[col].dt.month
        df[col + "_day"] = df[col].dt.day

df = df.drop(columns=[c for c in ["policy_bind_date", "incident_date"] if c in df.columns])

# ================== 4. 切成 X / y & 找出欄位型別 ==================
X = df.drop(columns=[target_col])
y = df[target_col]

cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
num_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

if cat_cols:
    X[cat_cols] = X[cat_cols].astype(str)

print("\nCategorical columns:", cat_cols)
print("Numeric columns:", num_cols)

# ================== 5. 前處理器 ==================
def make_preprocess():
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )

# ================== 6. 切訓練 / 測試集 ==================
if y.nunique() > 1:
    stratify_arg = y
else:
    stratify_arg = None
    print("WARNING: y 只有一個類別，無法 stratify。")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=stratify_arg,
    random_state=RANDOM_STATE,
)

print("\nTrain size:", X_train.shape, "Test size:", X_test.shape)
print("Train fraud ratio:", y_train.mean())
print("Test fraud ratio:", y_test.mean())

# ================== 7. 建兩個模型：Logistic + XGBoost ==================
# Logistic Regression
lr_model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    solver="liblinear",
    random_state=RANDOM_STATE,
)

# XGBoost（處理不平衡：scale_pos_weight）
pos_count = y_train.sum()
neg_count = len(y_train) - pos_count
scale_pos_weight = (neg_count / pos_count) if pos_count > 0 else 1.0

xgb_model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=RANDOM_STATE,
    scale_pos_weight=scale_pos_weight,
)

models = {
    "Logistic Regression": lr_model,
    "XGBoost": xgb_model,
}

# ================== 8. 共用：原始欄位名稱 mapping function ==================
def get_parent_name(feat_name: str) -> str:
    """
    從像 'cat__incident_state_CA' 或 'num__age' 這種展開後名稱中，
    找出對應的原始欄位（incident_state、age 等）。
    """
    parts = feat_name.split("__", 1)
    rest = parts[1] if len(parts) == 2 else parts[0]

    for col in cat_cols + num_cols:
        if rest == col or rest.startswith(col + "_"):
            return col
    return rest

# ================== 9. 評估 function（兩個模型都會用） ==================
def evaluate_model(model_name, base_model):
    print("\n" + "=" * 60)
    print(f"=== {model_name} ===")

    preprocess = make_preprocess()
    clf = Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("model", base_model),
        ]
    )

    # 訓練
    clf.fit(X_train, y_train)

    # 預測
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]

    # ---- 數字指標 ----
    cm = confusion_matrix(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_proba)

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    print(f"\nROC-AUC: {roc_auc:.4f}")

    # ---- KPI Summary ----
    tp = int(((y_test == 1) & (y_pred == 1)).sum())
    fp = int(((y_test == 0) & (y_pred == 1)).sum())
    tn = int(((y_test == 0) & (y_pred == 0)).sum())
    fn = int(((y_test == 1) & (y_pred == 0)).sum())

    kpis = {
        "Accuracy": round(acc, 4),
        "Precision (fraud)": round(prec, 4),
        "Recall (fraud)": round(rec, 4),
        "F1 (fraud)": round(f1, 4),
        "ROC-AUC": round(roc_auc, 4),
        "False positives (count)": fp,
        "False negatives (count)": fn,
        "Predicted fraud cases (test set)": int(y_pred.sum()),
    }

    print("\nKPI Summary:")
    for k, v in kpis.items():
        print(f" - {k}: {v}")

    # ---- Confusion Matrix Heatmap ----
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

    # ---- ROC Curve ----
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    roc_auc_val = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc_val:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random guess")
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title(f"ROC Curve - {model_name}")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

    # ---- Precision-Recall Curve ----
    precision, recall, thresholds_pr = precision_recall_curve(y_test, y_proba)
    avg_prec = average_precision_score(y_test, y_proba)

    plt.figure()
    plt.plot(recall, precision, label=f"PR curve (AP = {avg_prec:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve - {model_name}")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.show()

    # ---- Feature Importances / Coefficients ----
    preprocess_fitted = clf.named_steps["preprocess"]
    feature_names = preprocess_fitted.get_feature_names_out()
    model_fitted = clf.named_steps["model"]

    if isinstance(model_fitted, LogisticRegression):
        # Logistic 用係數，拿絕對值來當重要度
        importances = np.abs(model_fitted.coef_[0])
    else:
        # XGBoost 用 feature_importances_
        importances = model_fitted.feature_importances_

    feat_importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False)

    print(f"\n=== Top 20 展開後特徵重要度 ({model_name}) ===")
    print(feat_importance_df.head(20))

    # 展開後 top N 特徵圖
    n_top = 20
    top_feats = feat_importance_df.head(n_top)

    plt.figure(figsize=(8, 6))
    plt.barh(range(len(top_feats)), top_feats["importance"][::-1])
    plt.yticks(range(len(top_feats)), top_feats["feature"][::-1])
    plt.xlabel("Importance")
    plt.title(f"Top {n_top} Expanded Features - {model_name}")
    plt.tight_layout()
    plt.show()

    # ---- 依原始欄位加總的重要度 ----
    feat_importance_df["parent"] = feat_importance_df["feature"].apply(get_parent_name)

    parent_importance = (
        feat_importance_df
        .groupby("parent")["importance"]
        .sum()
        .sort_values(ascending=False)
    )

    print(f"\n=== 依原始欄位加總後的重要度（前 20 名） - {model_name} ===")
    print(parent_importance.head(20))

    plt.figure(figsize=(8, 6))
    parent_importance.head(20).sort_values().plot(kind="barh")
    plt.xlabel("Total Importance")
    plt.title(f"Top 20 Feature Importances by Original Column - {model_name}")
    plt.tight_layout()
    plt.show()

    # ---- Top flagged cases ----
    sample_out = X_test.copy()
    sample_out["true_label"] = y_test
    sample_out["pred_prob"] = y_proba
    sample_out["pred_label"] = y_pred
    sample_out = sample_out.sort_values("pred_prob", ascending=False).head(20)

    print(f"\n=== Top 20 flagged cases (highest predicted fraud probability) - {model_name} ===")
    print(sample_out)

    return {
        "pipeline": clf,
        "kpis": kpis,
        "feature_importance": feat_importance_df,
        "parent_importance": parent_importance,
        "top_cases": sample_out,
    }

# ================== 10. 依序跑兩個模型 ==================
results = {}
for name, model in models.items():
    results[name] = evaluate_model(name, model)

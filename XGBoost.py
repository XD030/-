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
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline

# ================== 0. 基本設定 ==================
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ================== 1. 讀取資料 ==================
# 方法 1：Excel 跟 .py 放同一個資料夾，改這個檔名就好
EXCEL_FILE_NAME = "Worksheet in Case Study question 2.xlsx"

# 方法 2：如果要用絕對路徑，就改這一行，然後把下面的 file_path 換成 EXCEL_FULL_PATH
# EXCEL_FULL_PATH = r"C:\Users\hansl\Desktop\金融大數據\Worksheet in Case Study question 2.xlsx"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(BASE_DIR, EXCEL_FILE_NAME)
# 若改成絕對路徑就寫：
# file_path = EXCEL_FULL_PATH

print("Loading:", file_path)
if not os.path.exists(file_path):
    raise FileNotFoundError(f"找不到檔案：{file_path}")

# 若出現缺 openpyxl 的錯誤，需要先在 Anaconda Prompt 裡裝：
#   pip install openpyxl
df = pd.read_excel(file_path, engine="openpyxl")

print("Initial shape:", df.shape)
print("Columns:", df.columns.tolist())

# ================== 2. 處理目標欄位 ==================
# fraud_reported：Y / N -> 1 / 0（兼容一些奇怪寫法）
target_col = "fraud_reported"

df[target_col] = (
    df[target_col]
    .astype(str)
    .str.strip()
    .str.upper()
    .map({"Y": 1, "YES": 1, "1": 1, "N": 0, "NO": 0, "0": 0})
)

# 若有缺失就當 0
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

# 拆完就可以把原本日期欄位丟掉（如果存在）
df = df.drop(columns=[c for c in ["policy_bind_date", "incident_date"] if c in df.columns])

# ================== 4. 切成 X / y ==================
X = df.drop(columns=[target_col])
y = df[target_col]

# 找出類別欄位 / 數值欄位
cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
num_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

# 把所有類別欄位通通轉成字串，避免混型別
if cat_cols:
    X[cat_cols] = X[cat_cols].astype(str)

print("\nCategorical columns:", cat_cols)
print("Numeric columns:", num_cols)

# ================== 5. 前處理 + XGBoost 模型 ==================
preprocess = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols),
    ]
)

# 處理類別不平衡：scale_pos_weight = (負樣本 / 正樣本)
pos_count = y.sum()
neg_count = len(y) - pos_count
if pos_count > 0:
    scale_pos_weight = neg_count / pos_count
else:
    scale_pos_weight = 1.0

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

clf = Pipeline(
    steps=[
        ("preprocess", preprocess),
        ("model", xgb_model),
    ]
)

# ================== 6. 切訓練 / 測試集 ==================
# 若只有一個類別就不能 stratify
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

# ================== 7. 訓練模型 ==================
clf.fit(X_train, y_train)

# ================== 8. 評估模型 ==================
y_pred = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)[:, 1]

print("\n=== Confusion Matrix ===")
cm = confusion_matrix(y_test, y_pred)
print(cm)

print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred, digits=4))

roc_auc = roc_auc_score(y_test, y_proba)
print(f"\nROC-AUC: {roc_auc:.4f}")

# ===== 9. 畫 ROC 曲線 =====
fpr, tpr, thresholds = roc_curve(y_test, y_proba)
roc_auc_val = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc_val:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random guess")
plt.xlabel("False Positive Rate (1 - Specificity)")
plt.ylabel("True Positive Rate (Recall)")
plt.title("ROC Curve - XGBoost Fraud Detection")
plt.legend(loc="lower right")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# ===== 10. 畫 Precision-Recall 曲線 =====
precision, recall, thresholds_pr = precision_recall_curve(y_test, y_proba)
avg_prec = average_precision_score(y_test, y_proba)

plt.figure()
plt.plot(recall, precision, label=f"PR curve (AP = {avg_prec:.3f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve - XGBoost Fraud Detection")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend(loc="lower left")
plt.tight_layout()
plt.show()

# ===== 11. XGBoost 特徵重要度（展開後特徵） =====
preprocess_fitted = clf.named_steps["preprocess"]
feature_names = preprocess_fitted.get_feature_names_out()

xgb = clf.named_steps["model"]
importances = xgb.feature_importances_

feat_importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values("importance", ascending=False)

print("\n=== Top 20 展開後特徵重要度 ===")
print(feat_importance_df.head(20))

# 畫前 20 個最重要「展開後特徵」長條圖
n_top = 20
top_feats = feat_importance_df.head(n_top)

plt.figure(figsize=(8, 6))
plt.barh(range(len(top_feats)), top_feats["importance"][::-1])
plt.yticks(range(len(top_feats)), top_feats["feature"][::-1])
plt.xlabel("Importance")
plt.title("Top Feature Importances (Expanded Features) - XGBoost")
plt.tight_layout()
plt.show()

# ===== 12. 依「原始欄位」加總的重要度 =====
def get_parent_name(feat_name: str) -> str:
    """
    從像 'cat__incident_state_CA' 或 'num__age' 這種名稱中，
    找出對應的原始欄位名稱（incident_state、age 等）。
    """
    parts = feat_name.split("__", 1)
    rest = parts[1] if len(parts) == 2 else parts[0]

    # 根據原本欄位名稱來對應
    for col in cat_cols + num_cols:
        if rest == col or rest.startswith(col + "_"):
            return col
    return rest  # 找不到就直接回傳剩下字串

feat_importance_df["parent"] = feat_importance_df["feature"].apply(get_parent_name)

parent_importance = (
    feat_importance_df
    .groupby("parent")["importance"]
    .sum()
    .sort_values(ascending=False)
)

print("\n=== 依原始欄位加總後的重要度（前 20 名） ===")
print(parent_importance.head(20))

plt.figure(figsize=(8, 6))
parent_importance.head(20).sort_values().plot(kind="barh")
plt.xlabel("Total Importance")
plt.title("Top 20 Feature Importances by Original Column - XGBoost")
plt.tight_layout()
plt.show()

# ===== 13. KPI Summary + Top flagged cases =====
tp = int(((y_test == 1) & (y_pred == 1)).sum())
fp = int(((y_test == 0) & (y_pred == 1)).sum())
tn = int(((y_test == 0) & (y_pred == 0)).sum())
fn = int(((y_test == 1) & (y_pred == 0)).sum())

kpis = {
    "Accuracy": round(accuracy_score(y_test, y_pred), 4),
    "Precision (fraud)": round(precision_score(y_test, y_pred, zero_division=0), 4),
    "Recall (fraud)": round(recall_score(y_test, y_pred, zero_division=0), 4),
    "F1 (fraud)": round(f1_score(y_test, y_pred, zero_division=0), 4),
    "ROC-AUC": round(roc_auc, 4),
    "False positives (count)": fp,
    "False negatives (count)": fn,
    "Predicted fraud cases (test set)": int(y_pred.sum()),
}

print("\n=== KPI Summary ===")
for k, v in kpis.items():
    print(f" - {k}: {v}")

# Top 被模型認為最可疑的 case
sample_out = X_test.copy()
sample_out["true_label"] = y_test
sample_out["pred_prob"] = y_proba
sample_out["pred_label"] = y_pred
sample_out = sample_out.sort_values("pred_prob", ascending=False).head(20)

print("\n=== Top 20 flagged cases (highest predicted fraud probability) ===")
print(sample_out)

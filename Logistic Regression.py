import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# ================== 基本設定 ==================
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ================== 讀取檔案 ==================
# 方法 1：Excel 跟 .py 放同一個資料夾，改這個檔名就好
EXCEL_FILE_NAME = "Worksheet in Case Study question 2.xlsx"

# 方法 2：如果你想直接寫絕對路徑，就改這一行
# EXCEL_FULL_PATH = r"C:\Users\hansl\Desktop\金融大數據\Worksheet in Case Study question 2.xlsx"

# 用「程式所在資料夾」當作基準，組出完整路徑
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(BASE_DIR, EXCEL_FILE_NAME)
# 如果你想用絕對路徑就把上面兩行改成：
# file_path = EXCEL_FULL_PATH

print("Loading:", file_path)

if not os.path.exists(file_path):
    raise FileNotFoundError(f"找不到檔案：{file_path}\n請確認檔名或路徑是否正確。")

# 如果這裡跳出缺 openpyxl 的錯誤，要先安裝：
#   pip install openpyxl
df = pd.read_excel(file_path, engine="openpyxl")

df.columns = [c.strip() for c in df.columns]
print("Initial shape:", df.shape)
print("Columns:", df.columns.tolist())

# ================== 目標欄位處理 ==================
target_col = "fraud_reported"
df[target_col] = (
    df[target_col]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({
        "y": 1, "yes": 1, "true": 1, "1": 1, "fraud": 1,
        "n": 0, "no": 0, "false": 0, "0": 0
    })
)

# 再試一次單純 y / n
df[target_col] = df[target_col].fillna(
    df[target_col].astype(str).str.strip().str.lower().map({"y": 1, "n": 0})
)

# 最後 fallback：轉成數字，不行就當 0
df[target_col] = pd.to_numeric(df[target_col], errors="coerce").fillna(0).astype(int)
print("\nTarget value counts:")
print(df[target_col].value_counts())

# ================== 基本清理 & 拿掉 ID 欄位 ==================
df = df.drop_duplicates().reset_index(drop=True)

drop_cols = ["policy_number", "insured_zip", "incident_location", "auto_model"]
for c in drop_cols:
    if c in df.columns:
        df = df.drop(columns=c)

# ================== 日期欄位轉特徵 ==================
date_cols = [c for c in ["policy_bind_date", "incident_date"] if c in df.columns]
for d in date_cols:
    df[d] = pd.to_datetime(df[d], errors="coerce")
    df[f"{d}_year"]  = df[d].dt.year.fillna(-1).astype(int)
    df[f"{d}_month"] = df[d].dt.month.fillna(-1).astype(int)
    df[f"{d}_day"]   = df[d].dt.day.fillna(-1).astype(int)
    df[f"{d}_dow"]   = df[d].dt.dayofweek.fillna(-1).astype(int)
    # 轉成 epoch 秒數
    df[f"{d}_epoch"] = df[d].astype("int64").div(10**9).fillna(-1).astype(int)

df = df.drop(columns=date_cols, errors="ignore")

# ================== Yes/No 類欄位標準化 ==================
bool_candidates = ["police_report_available", "property_damage"]
for c in bool_candidates:
    if c in df.columns:
        df[c] = df[c].astype(str).str.strip().str.lower().map({
            "yes": 1, "y": 1, "true": 1, "t": 1,
            "no": 0, "n": 0, "false": 0, "f": 0
        }).where(lambda s: s.notna(), df[c])

# ================== 類別型欄位 Label Encoding ==================
cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
cat_cols = [c for c in cat_cols if c != target_col]
encoders = {}
MAX_CARDINALITY = 50

for c in cat_cols:
    df[c] = df[c].fillna("MISSING").astype(str)
    if df[c].nunique() > MAX_CARDINALITY:
        top_vals = df[c].value_counts().nlargest(MAX_CARDINALITY).index
        df[c] = df[c].where(df[c].isin(top_vals), "OTHER")
    le = LabelEncoder()
    df[c] = le.fit_transform(df[c])
    encoders[c] = le

print("\nCategorical columns encoded:", cat_cols)

# 萬一還有非數值欄位就全部丟掉
non_numeric = df.select_dtypes(exclude=[np.number]).columns.tolist()
if non_numeric:
    print("Dropping unexpected non-numeric columns:", non_numeric)
    df = df.drop(columns=non_numeric)

# ================== 切訓練 / 測試，標準化 ==================
X = df.drop(columns=[target_col])
y = df[target_col]

fraud_ratio = y.mean()
print(f"\nFraud ratio: {fraud_ratio:.4f}")
if fraud_ratio == 0:
    print("WARNING: 沒有任何標成 fraud 的樣本，監督式模型學不到真正的詐欺，建議只看 IsolationForest。")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    stratify=y if fraud_ratio > 0 else None,
    random_state=RANDOM_STATE
)

scaler = StandardScaler()
X_train_scaled = pd.DataFrame(
    scaler.fit_transform(X_train.fillna(0)),
    columns=X_train.columns,
    index=X_train.index
)
X_test_scaled = pd.DataFrame(
    scaler.transform(X_test.fillna(0)),
    columns=X_test.columns,
    index=X_test.index
)

print("\nTrain shape:", X_train_scaled.shape, "Test shape:", X_test_scaled.shape)
print("Train fraud ratio:", (y_train.mean() if len(y_train) > 0 else 0))
print("Test fraud ratio:", (y_test.mean() if len(y_test) > 0 else 0))

# ================== 非監督：Isolation Forest ==================
contamination = max(0.01, float(y_train.mean()) if y_train.mean() > 0 else 0.05)
iso = IsolationForest(
    n_estimators=200,
    contamination=contamination,
    random_state=RANDOM_STATE
)
iso.fit(X_train_scaled)
iso_test_preds = iso.predict(X_test_scaled)       # -1 anomaly, 1 normal
iso_test_preds = np.where(iso_test_preds == -1, 1, 0)

# ================== 監督：Logistic Regression ==================
lr_metrics = None
if y_train.mean() > 0:
    log = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="liblinear",
        random_state=RANDOM_STATE
    )
    log.fit(X_train_scaled, y_train)
    y_pred = log.predict(X_test_scaled)
    y_prob = log.predict_proba(X_test_scaled)[:, 1]
    lr_metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0)
    }
else:
    print("Skipping supervised training because there are no positive labels.")

# ================== 評估與圖 ==================
iso_metrics = {
    "Accuracy": accuracy_score(y_test, iso_test_preds),
    "Precision": precision_score(y_test, iso_test_preds, zero_division=0),
    "Recall": recall_score(y_test, iso_test_preds, zero_division=0),
    "F1": f1_score(y_test, iso_test_preds, zero_division=0)
}

print("\nIsolationForest metrics:",
      {k: round(v, 4) for k, v in iso_metrics.items()})
if lr_metrics:
    print("LogisticRegression metrics:",
          {k: round(v, 4) for k, v in lr_metrics.items()})

# 混淆矩陣
if lr_metrics:
    cm = confusion_matrix(y_test, y_pred)
    title = "Confusion Matrix - Logistic Regression"
else:
    cm = confusion_matrix(y_test, iso_test_preds)
    title = "Confusion Matrix - Isolation Forest"

plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title(title)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# 機率分布（只有有 Logistic 時才畫）
if lr_metrics:
    plt.figure(figsize=(8, 4))
    sns.histplot(y_prob, bins=30, kde=True)
    plt.title("Predicted Fraud Probability (Logistic Regression)")
    plt.xlabel("Probability")
    plt.show()

# Logistic 係數當成 feature importance
if lr_metrics:
    coefs = pd.Series(log.coef_[0],
                      index=X_train_scaled.columns).sort_values(ascending=False)
    plt.figure(figsize=(8, 6))
    sns.barplot(x=coefs.values[:15], y=coefs.index[:15])
    plt.title("Top 15 features (positive coef => increases fraud probability)")
    plt.show()

# ================== KPI Summary ==================
tp = int(((y_test == 1) & (y_pred == 1)).sum()) if lr_metrics else 0
fp = int(((y_test == 0) & (y_pred == 1)).sum()) if lr_metrics else int(((y_test == 0) & (iso_test_preds == 1)).sum())
tn = int(((y_test == 0) & (y_pred == 0)).sum()) if lr_metrics else int(((y_test == 0) & (iso_test_preds == 0)).sum())
fn = int(((y_test == 1) & (y_pred == 0)).sum()) if lr_metrics else 0

kpis = {
    "Fraud detection accuracy": round(
        (tp + tn) / max((tp + tn + fp + fn), 1), 4
    ) if lr_metrics else round(iso_metrics["Accuracy"], 4),
    "Precision (fraud)": round(
        lr_metrics["Precision"], 4
    ) if lr_metrics else round(iso_metrics["Precision"], 4),
    "Recall (fraud)": round(
        lr_metrics["Recall"], 4
    ) if lr_metrics else round(iso_metrics["Recall"], 4),
    "F1 (fraud)": round(
        lr_metrics["F1"], 4
    ) if lr_metrics else round(iso_metrics["F1"], 4),
    "False positives (count)": fp,
    "False negatives (count)": fn,
    "Predicted fraud cases (test set)": int(
        y_pred.sum()
    ) if lr_metrics else int(iso_test_preds.sum())
}

print("\nKPI Summary:")
for k, v in kpis.items():
    print(f" - {k}: {v}")

# ================== 把被標成詐欺的樣本列出來 ==================
if lr_metrics:
    sample_out = X_test_scaled.copy()
    sample_out["true"] = y_test
    sample_out["pred_prob"] = y_prob
    sample_out["pred_label"] = y_pred
    sample_out = sample_out.sort_values("pred_prob", ascending=False).head(20)
else:
    sample_out = X_test_scaled.copy()
    sample_out["true"] = y_test
    sample_out["pred_label"] = iso_test_preds
    sample_out = sample_out[sample_out["pred_label"] == 1].head(20)

print("\nTop flagged cases sample:")
print(sample_out)

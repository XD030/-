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
#設定亂數抽樣，使每次亂數結果一次

# ================== 1. 讀取資料 ==================
# __file__ 是這支 .py 的檔案路徑。
# BASE_DIR = 這支程式所在的資料夾。
# file_path = BASE_DIR + Excel 檔名，這樣只要把 Excel 放在跟 .py 同資料夾就行。
EXCEL_FILE_NAME = "Worksheet in Case Study question 2.xlsx"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(BASE_DIR, EXCEL_FILE_NAME)

# 確認檔案存在，避免後面一大串錯誤。
print("Loading:", file_path)
if not os.path.exists(file_path):
    raise FileNotFoundError(f"找不到檔案：{file_path}")

# 用 pandas 讀 Excel 並將這些資料儲存為一個名為 df 的 Pandas DataFrame 物件，以便後續進行資料分析、處理和計算。
df = pd.read_excel(file_path, engine="openpyxl")
print("Initial shape:", df.shape)
print("Columns:", df.columns.tolist())

# ================== 2. 處理目標欄位 ==================
''' 
    astype(str)：不管原本是字串還是數值，一律變成字串。
   .str.strip()：去前後空白。
   .str.upper()：統一大寫。
   .map({...})：map 到 0/1。
'''
target_col = "fraud_reported"

df[target_col] = (
    df[target_col]
    .astype(str)
    .str.strip()
    .str.upper()
    .map({"Y": 1, "YES": 1, "1": 1, "N": 0, "NO": 0, "0": 0})
)
df[target_col] = df[target_col].fillna(0).astype(int)
'''
    .fillna(0)：如果有 map 不到（變 NaN），先當作 0（保守認為不是詐欺）。
    .astype(int)：最後變成 int 0/1。
'''

print("\nTarget value counts:")
print(df[target_col].value_counts())
# value_counts() 則是看：test / train 裡，1 的比例是多少，確認樣本不平衡情形。

# ================== 3. 日期欄位拆成年月日 ==================
'''
    pd.to_datetime：把日期欄位轉成 datetime 型態。
    .dt.year / month / day 拆成三個數值特徵。
    原本的日期欄去掉，只留下 year/month/day。
    → 這樣模型可以學到「什麼月份、哪一年」比較容易出現詐欺。
'''
for col in ["policy_bind_date", "incident_date"]:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")
        df[col + "_year"] = df[col].dt.year
        df[col + "_month"] = df[col].dt.month
        df[col + "_day"] = df[col].dt.day

df = df.drop(columns=[c for c in ["policy_bind_date", "incident_date"] if c in df.columns])

# ================== 4. 切成 X / y & 找出欄位型別 ==================
'''
    X：所有特徵（除了 target）。
    y：目標欄位（0/1）。
    cat_cols：型態是 object 的欄位，當作類別特徵。
    num_cols：其他欄位（int / float / bool 等）當作數值特徵。
'''
X = df.drop(columns=[target_col])
y = df[target_col]

cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
num_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

# 保險起見，全部類別欄統一轉字串，避免有出錯。
if cat_cols:
    X[cat_cols] = X[cat_cols].astype(str)

print("\nCategorical columns:", cat_cols)
print("Numeric columns:", num_cols)

# ================== 5. 前處理器 ==================
'''
    對 cat_cols：
        用 OneHotEncoder 做 one-hot encoding
        handle_unknown="ignore"：test set 出現訓練沒看過的類別，會自動忽略，不會炸錯。

    對 num_cols：
        "passthrough"：數值欄不做任何處理，直接丟進模型。

    之後在 Pipeline 裡用 "preprocess" 這一步，把 raw X 轉成模型可以用的矩陣。
'''
def make_preprocess():
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )

# ================== 6. 切訓練 / 測試集 ==================
# stratify = y(stratify_arg) 的用意：train / test 中 1 的比例要跟原本一樣（因為 fraud case 通常很少）。
if y.nunique() > 1:
    stratify_arg = y
else:
    stratify_arg = None
    print("WARNING: y 只有一個類別，無法 stratify。")

# 80% 當訓練集，20% 當測試集。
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
'''
    max_iter=2000：迭代上限拉高，避免收斂失敗。

    class_weight="balanced"：自動依據類別比例調整權重，
        → 少數類別 (fraud) 的錯誤會被放大。

    solver="liblinear"：適合中小型資料的 binary/logistic。
'''
lr_model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    solver="liblinear",
    random_state=RANDOM_STATE,
)

# XGBoost（處理不平衡：scale_pos_weight）
pos_count = y_train.sum()
neg_count = len(y_train) - pos_count
# scale_pos_weight = (#negative / #positive) → fraud(詐欺) 越少，正類別越「加權」。
scale_pos_weight = (neg_count / pos_count) if pos_count > 0 else 1.0

'''
    標準的 binary classification 設定。
    subsample、colsample_bytree < 1：有點像 bagging，增加泛化能力。
    scale_pos_weight 讓模型對 fraud 的錯誤更敏感。
'''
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

# 這樣後面可以用迴圈把兩個模型一起跑。
models = {
    "Logistic Regression": lr_model,
    "XGBoost": xgb_model,
}

# ================== 8. 共用：原始欄位名稱 mapping function ==================
'''
    One-Hot 之後的特徵名稱會像：
        cat__incident_state_CA
        cat__incident_state_NY
        num__age
    你想要知道「哪個原始欄位最重要」，就需要把這些展開後的 feature 再 map 回 parent column。
'''
def get_parent_name(feat_name: str) -> str:
    """
    從像 'cat__incident_state_CA' 或 'num__age' 這種展開後名稱中，
    找出對應的原始欄位（incident_state、age 等）。
    先 split("__", 1)：
        把前面 cat__ or num__ 去掉。

    然後看剩下的字串是以哪個 col 為前綴，
    就把那個 col 當作原始欄位。
    之後用在「依原始欄位加總重要度」。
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
    '''
    Pipeline 把：
        前處理 (preprocess)
        模型 (model)
        串成一條線：呼叫 fit、predict 的時候會自動先做前處理再丟給模型。
    '''
    clf = Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("model", base_model),
        ]
    )

    # 訓練
    clf.fit(X_train, y_train)

    # 預測
    '''
        y_pred：模型預測的標籤（0/1）。
        y_proba：預測為 1（fraud）的機率。
    '''
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]

    # ---- 數字指標 ----
    '''
    指標概念：
        Accuracy：整體正確率。
        Precision (fraud)：被預測成 fraud 的案件中，有多少是真的 fraud。
            → 銀行、保險常在意「誤報率」(false positive)。
        Recall (fraud)：真的 fraud 中，有多少被抓到。
            → 在意漏網之魚 (false negative)。
        F1：precision 跟 recall 的調和平均。
        ROC-AUC：在所有閾值下的區別能力。
    '''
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
    # 用布林運算計算 TP/FP/TN/FN 的件數，方便解釋「誤殺多少、漏抓多少」。
    tp = int(((y_test == 1) & (y_pred == 1)).sum())
    fp = int(((y_test == 0) & (y_pred == 1)).sum())
    tn = int(((y_test == 0) & (y_pred == 0)).sum())
    fn = int(((y_test == 1) & (y_pred == 0)).sum())

    # kpis 字典就是把這些 summary 指標收集起來，回傳給外面用。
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
    # 用 heatmap 畫出 confusion matrix，視覺化 TP/FP/TN/FN。
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

    # ---- ROC Curve ----
    '''
        fpr = False Positive Rate (x 軸)
        tpr = True Positive Rate (Recall, y 軸)
        用機率 y_proba 用不同 threshold 掃過，畫 ROC 曲線。
    '''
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
    # 這個對 高度不平衡資料（fraud detection）特別有用，因為只看 ROC 有時會太樂觀。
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
    # 先抓出「訓練完的前處理器」跟「訓練完的模型」，再拿特徵名稱與重要度。
    preprocess_fitted = clf.named_steps["preprocess"]
    feature_names = preprocess_fitted.get_feature_names_out()
    model_fitted = clf.named_steps["model"]

    if isinstance(model_fitted, LogisticRegression):
        # Logistic 用係數，係數 coef_ 的絕對值當作重要度（係數越大，影響越大）。
        importances = np.abs(model_fitted.coef_[0])
    else:
        # XGBoost 用 feature_importances_（樹模型內建的重要度）
        importances = model_fitted.feature_importances_

    feat_importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False)
    '''
    用第 8 步的 get_parent_name() 把每個展開後的特徵，拉回「原本是哪一個欄位」。
    groupby 後加總 importance，就變成：
    「整個 incident_state 這個欄位的總影響力」
    「整個 insured_education_level 的影響力」
    '''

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
    '''
    把 test set 的 feature 列出來，加上真實標籤 / 預測機率 / 預測標籤。
    按照預測機率由高到低排序，取前 20 個 →「模型覺得最可疑的 20 件 case」。
    '''
    sample_out = X_test.copy()
    sample_out["true_label"] = y_test
    sample_out["pred_prob"] = y_proba
    sample_out["pred_label"] = y_pred
    sample_out = sample_out.sort_values("pred_prob", ascending=False).head(20)

    print(f"\n=== Top 20 flagged cases (highest predicted fraud probability) - {model_name} ===")
    print(sample_out)

    # 最後 return 一個 dict，把所有重要資訊傳回外面：
    return {
        "pipeline": clf,
        "kpis": kpis,
        "feature_importance": feat_importance_df,
        "parent_importance": parent_importance,
        "top_cases": sample_out,
    }

# ================== 10. 依序跑兩個模型 ==================
'''
用字典迴圈：
    name = "Logistic Regression" / "XGBoost"
    model = 對應的 sklearn / xgboost 模型

每個丟進 evaluate_model，回傳的結果丟到 results 裡：
    results["Logistic Regression"]["kpis"]
    results["XGBoost"]["feature_importance"]
    之類可以後續拿來比較。
'''
results = {}
for name, model in models.items():
    results[name] = evaluate_model(name, model)

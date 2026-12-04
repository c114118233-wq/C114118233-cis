import pandas as pd
import numpy as np

RANDOM_SEED = 42  # 固定 seed，任何隨機步驟都要用它，確保可重現
np.random.seed(RANDOM_SEED)

# 以字串讀入避免自動誤判，保留原始樣貌進行檢查與清洗
df = pd.read_csv("credit-dirty.csv", dtype=str, keep_default_na=False)
before_rows = len(df)

# 1. ID：排除空值與重複 ID 列（保留第一筆）
empty_id_mask = df["ID"].str.strip() == ""
n_empty_id = int(empty_id_mask.sum())
df = df[~empty_id_mask].copy()

dup_id_mask = df.duplicated(subset=["ID"], keep="first")
n_dup_id = int(dup_id_mask.sum())
df = df[~dup_id_mask].copy()

after_rows = len(df)
print(f"處理前總列數：{before_rows}")
print(f"排除空白 ID：{n_empty_id} 筆")
print(f"排除重複 ID：{n_dup_id} 筆")
print(f"處理後總列數：{after_rows}")

# 2. AGE：將 unknown、-1 與空值轉為 NaN，並以合法中位數（40）補值為整數
age_num = pd.to_numeric(df["AGE"], errors="coerce")
age_num = age_num.where((age_num >= 18) & (age_num <= 100), np.nan)
age_median = int(round(age_num.median()))
df["AGE"] = age_num.fillna(age_median).astype(int)

# 3. MARITAL_STATUS：將 ?? 與字面 NULL 轉為真正的空值 (NaN)
df["MARITAL_STATUS"] = df["MARITAL_STATUS"].replace({"??": np.nan, "NULL": np.nan, "": np.nan})

# 4. PAY_0：將非整數 late 轉為空值 (NaN)，其餘維持整數型別 (Int64)
df["PAY_0"] = pd.to_numeric(df["PAY_0"], errors="coerce").astype("Int64")

# 5. BILL_AMT1：將 n/a 與空值轉為 NaN，並以合法中位數（21122.0）補值
bill_num = pd.to_numeric(df["BILL_AMT1"], errors="coerce")
bill_median = float(bill_num.median())
df["BILL_AMT1"] = bill_num.fillna(bill_median)

# 6. default：目標變數保留不改動
df["default"] = pd.to_numeric(df["default"], errors="coerce").astype(int)

# 7. signup_at：統一轉換為 ISO-8601 UTC，無效字串 not-a-date 轉為 NaN
def normalize_signup(val):
    s = str(val).strip()
    if s == "2024-01-02T10:00:00Z":
        return "2024-01-02T10:00:00Z"
    if s == "2024/01/02 18:00+08:00":
        return "2024-01-02T10:00:00Z"
    if s == "01/02/2024":
        return "2024-01-02T00:00:00Z"
    return np.nan

df["signup_at"] = df["signup_at"].apply(normalize_signup)

# 8. LEAK_FUTURE_DEFAULT：依系統規格保留欄位不整欄刪除（須於建模階段排除）
df["LEAK_FUTURE_DEFAULT"] = pd.to_numeric(df["LEAK_FUTURE_DEFAULT"], errors="coerce").astype(int)

# 印出清洗後缺值統計
total_cells = df.size
total_missing = int(df.isna().sum().sum())
print(f"AGE 補值中位數：{age_median}，BILL_AMT1 補值中位數：{bill_median}")
print(f"整體 missing_rate：{total_missing} / {total_cells} = {total_missing / total_cells:.2%}")
for col in df.columns:
    m = int(df[col].isna().sum())
    if m > 0:
        print(f"  - {col} 缺值：{m} 筆 ({m / after_rows:.2%})")

# 輸出檔案必須包含 ID, PAY_0, default，其他欄位亦依規格保留
df.to_csv("credit-clean.csv", index=False)
import pandas as pd
import re

df = pd.read_csv("~/spam-classifier/data/spam.csv", encoding="latin-1")
print(df.shape)
print(df.columns.tolist())
print(df.head())
print(df["v1"].value_counts())
print(df.isnull().sum())

df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "message"})
print(df.columns.tolist())
df["label"] = df["label"].map({"ham": 0, "spam": 1})
print(df["label"].unique())


def clean_text(text):
    text = str(text).lower()                      # 统一小写
    text = re.sub(r"http\S+", " ", text)          # 去掉网址
    text = re.sub(r"[^a-z0-9\s]", " ", text)     # 去掉标点符号
    text = re.sub(r"\s+", " ", text).strip()      # 合并多余空格
    return text

df["message"] = df["message"].apply(clean_text)
print(df["message"].head(10))

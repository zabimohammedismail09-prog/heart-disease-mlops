import pandas as pd

df = pd.read_csv("data/heart.csv")

print(df.shape)
print(df.dtypes)
print(df.isnull().sum())
print(df["HeartDisease"].value_counts())
print(df.describe())
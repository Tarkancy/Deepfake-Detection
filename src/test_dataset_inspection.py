
import pandas as pd
from pathlib import Path

TEST_CSV = Path("data/processed/test_metadata.csv")

df = pd.read_csv(TEST_CSV)

print("=" * 50)
print("TEST DATASET ANALİZİ")
print("=" * 50)

print("\nToplam video:", len(df))

print("\nKlasör dağılımı:")
print(df["folder"].value_counts())

print("\nEtiket dağılımı:")
print(df["label"].value_counts(dropna=False))

print("\nEksik değerler:")
print(df.isnull().sum())

print("\nİlk 5 kayıt:")
print(df.head())

print("\nTEST DATASET ANALİZİ TAMAMLANDI!")

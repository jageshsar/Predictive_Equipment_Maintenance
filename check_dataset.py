import pandas as pd

# Load dataset
df = pd.read_csv("dataset/ai4i2020.csv")

# Display dataset information
print("\n========== DATASET INFORMATION ==========")

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nMachine Failure Distribution:")
print(df["Machine failure"].value_counts())

print("\nFailure Type Distribution:")

failure_columns = ["TWF", "HDF", "PWF", "OSF", "RNF"]

for column in failure_columns:
    print(f"\n{column}:")
    print(df[column].value_counts())
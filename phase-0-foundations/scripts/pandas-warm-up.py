import sys
import pandas as pd

print("Load CSV " + "=" * 20)
try:
    df = pd.read_csv(r"./supermarket_sales_analysis.csv")
    print("CSV Loaded successfully")
except FileNotFoundError as e:
    print(e)
    sys.exit()


# Describe
print("\nDescribe " + "=" * 20)
print(df.describe())

# GroupBy
print("\nRating per Branch " + "=" * 20)
print(df.groupby("branch")["rating"].mean().round(2))

print("\nGross Income per Branch " + "=" * 20)
print(df.groupby("branch")["gross_income"].sum().round(2))

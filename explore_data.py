import pandas as pd

# 1. Load the CSV files into Pandas DataFrames
clickbait_df = pd.read_csv("clickbait_data.csv")
tech_news_df = pd.read_csv("Tech_News_Headlines_2026.csv")

# 2. Print the column names so we know what we are working with
print("--- Clickbait Dataset Columns ---")
print(clickbait_df.columns.tolist())
print("\n--- Tech News Dataset Columns ---")
print(tech_news_df.columns.tolist())

# 3. Print the first 3 rows of each to see what the data looks like
print("\n--- Clickbait Data Sample ---")
print(clickbait_df.head(3))

print("\n--- Tech News Data Sample ---")
print(tech_news_df.head(3))
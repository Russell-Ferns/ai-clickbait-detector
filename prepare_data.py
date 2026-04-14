import pandas as pd

print("Loading datasets...")
clickbait_df = pd.read_csv("clickbait_data.csv")
tech_news_df = pd.read_csv("Tech_News_Headlines_2026.csv")

# 1. Format the Clickbait Data
# Keep only the headline and label, and rename them to standard Hugging Face format
cb_df = clickbait_df[['headline', 'clickbait']].copy()
cb_df.columns = ['text', 'label']

# 2. Format the Tech News Data
# NOTE: If you get a "KeyError: 'Title'", change 'Title' below to 'Headline' or whatever
# the column is actually named in your terminal output.
tn_df = tech_news_df[['Title']].copy() 

# This is real news, so we assign a label of 0 (Not Clickbait)
tn_df['label'] = 0
tn_df.columns = ['text', 'label']

# 3. Combine them into one unified dataset
final_df = pd.concat([cb_df, tn_df], ignore_index=True)

# 4. Shuffle the data thoroughly so the model doesn't just read all clickbait first
final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)

# 5. Save the final, clean dataset
final_df.to_csv("final_dataset.csv", index=False)

print("\n--- Success! ---")
print(f"Created final_dataset.csv with {len(final_df)} total headlines.")
print("\nHere is a sneak peek at your ready-to-train data:")
print(final_df.head())
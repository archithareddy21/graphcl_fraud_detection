import pandas as pd

# 1. Load the raw Kaggle file
df = pd.read_csv('GraphCL-Fraud-Detection/data/creditcard.csv')

# 2. Synthesize src/dst and account_id
df['src'] = 'A' + (df.index % 1000).astype(str)
df['dst'] = 'B' + (df.index // 1000).astype(str)
df = df.rename(columns={'Amount': 'amount', 'Class': 'y'})
df['account_id'] = df['src']

# 3. Split into unlabeled (for pretraining) and labeled
unlabeled = df.drop(columns=['y'])
labeled   = df

# 4. Save to the data folder
unlabeled.to_csv('GraphCL-Fraud-Detection/data/transactions_unlabeled.csv', index=False)
labeled.to_csv('GraphCL-Fraud-Detection/data/transactions_labeled.csv',     index=False)

print("Saved:",
      unlabeled.shape, "→ data/transactions_unlabeled.csv",
      labeled.shape,   "→ data/transactions_labeled.csv")

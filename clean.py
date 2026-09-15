import pandas as pd

# 1. Load
df = pd.read_csv("ev_cars_dataset.csv")

# 2. Drop unused columns
df = df.drop(columns=["trim", "dc_fast_charge_kw", "range_mi", "power_hp"])

# 3. Drop exact duplicates
df = df.drop_duplicates()

# 4. Strip whitespace in text columns
text_cols = ["brand", "model", "body_type", "drivetrain", "market_region"]
for c in text_cols:
    df[c] = df[c].astype(str).str.strip()

# 5. Optional: drop 'model' if predicting price (high cardinality)
# df = df.drop(columns=["model"])

# 6. Sanity check
assert df.isnull().sum().sum() == 0, "Unexpected nulls!"
assert (df["price_usd"] > 0).all()
assert (df["range_km"] > 0).all()

# 7. Reset index
df = df.reset_index(drop=True)

# 8. Save cleaned version
df.to_csv("ev_cars_clean.csv", index=False)
print("Cleaned shape:", df.shape)
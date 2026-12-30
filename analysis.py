import pandas as pd

df = pd.read_csv("Foodpanda_raw.csv")

# Date conversion
df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
df["signup_date"] = pd.to_datetime(df["signup_date"], errors="coerce")
df["last_order_date"] = pd.to_datetime(df["last_order_date"], errors="coerce")
df["rating_date"] = pd.to_datetime(df["rating_date"], errors="coerce")

# Force numeric types
numeric_cols = [
    "quantity",
    "price",
    "order_frequency",
    "loyalty_points",
    "rating"
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Optional: Ensure integer where appropriate
df["quantity"] = df["quantity"].astype(int)
df["order_frequency"] = df["order_frequency"].astype(int)
df["loyalty_points"] = df["loyalty_points"].astype(int)
df["rating"] = df["rating"].astype(int)

# Feature Engineering
df["revenue"] = df["price"] * df["quantity"]

df["frequency_tier"] = pd.qcut(
    df["order_frequency"], 
    4, 
    labels=["Low", "Medium", "High", "Very High"]
)

df["loyalty_tier"] = pd.qcut(
    df["loyalty_points"], 
    4, 
    labels=["Low", "Medium", "High", "Very High"]
)

delay_ratio = (
    df.groupby("customer_id")["delivery_status"]
    .apply(lambda x: (x == "Delayed").mean())
    .reset_index()
)

delay_ratio.columns = ["customer_id", "delay_ratio"]

df = df.merge(delay_ratio, on="customer_id", how="left")

df.to_csv("Foodpanda_clean.csv", index=False)

print("Preprocessing and feature engineering completed.")
"""Build compact Parquet files for the Streamlit dashboard from the cleaned Looker export.

Source files (not needed at runtime):
  /workspace/zippto_looker_dashboard.csv          -> data/orders_clean.parquet
  /workspace/zippto_looker/experiment_assignment.pkl -> data/experiment_assignment.parquet
  /workspace/zippto_looker/stores.pkl             -> data/stores.parquet
"""
import pandas as pd

SRC_CSV = "/workspace/zippto_looker_dashboard.csv"
LOOKER = "/workspace/zippto_looker"

c = pd.read_csv(SRC_CSV)
for col in ["store_id", "city", "status", "order_date", "order_week",
            "day_part", "hour_band", "experiment_group"]:
    c[col] = c[col].astype("category")
for col in ["order_hour", "since_launch", "since_launch_original_time", "is_delivered",
            "is_refunded", "is_on_time", "promised_minutes", "delivery_fee", "rider_cost"]:
    c[col] = c[col].astype("int8")
c["delivered_minutes"] = c["delivered_minutes"].astype("Int8")
# money columns stay float64 so sums match to the exact paisa
for col in ["gmv", "discount", "variable_margin", "store_night_cost_allocated", "contribution_margin"]:
    c[col] = c[col].astype("float64")
c.to_parquet("data/orders_clean.parquet", compression="zstd", index=False)

ea = pd.read_pickle(f"{LOOKER}/experiment_assignment.pkl")
ea = pd.DataFrame({
    "customer_id": ea.customer_id.astype(str),
    "experiment_group": ea.experiment_group.astype(str).astype("category"),
    "assigned_at": pd.to_datetime(ea.assigned_at),
})
ea.to_parquet("data/experiment_assignment.parquet", compression="zstd", index=False)

st = pd.read_pickle(f"{LOOKER}/stores.pkl")
st = pd.DataFrame({
    "store_id": st.store_id.astype(str),
    "city": st.city.astype(str),
    "night_enabled": st.night_enabled.astype(bool),
})
st.to_parquet("data/stores.parquet", compression="zstd", index=False)
print("done", len(c), len(ea), len(st))

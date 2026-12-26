# Zippto Night Owl Dashboard (Streamlit)

Interactive executive dashboard for the Zippto Night Owl assignment: night-delivery performance, unit economics and the free-delivery experiment (Aug to Nov 2026, night service launched 28 Sep 2026).

## What's inside

| File | Purpose |
|---|---|
| `app.py` | The Streamlit dashboard |
| `data/orders_clean.parquet` | 335,647 cleaned order rows (duplicates, test orders removed; times in IST) with Hour Band, Order Week, experiment group and contribution margin |
| `data/experiment_assignment.parquet` | All 42,000 assigned users (control 20,902, free_delivery 21,098) |
| `data/stores.parquet` | 28 stores with city and night_enabled flag |
| `requirements.txt` | Python dependencies |
| `prepare_data.py` | Optional: rebuilds the Parquet files from the cleaned CSV (not needed to run the app) |
| `verify.py` | Optional: checks every KPI against the verified answers |

**Sidebar filters:** City, Hour Band, Order Week, Experiment Group.

**KPI row:** Delivered Orders, Net GMV, AOV, Margin per Order, Night Repeat Rate, On-Time %.

**Tabs:**
1. **Overview & Unit Economics**: margin per order by city (with store drill-down), margin per order by hour band (with 0-23 hour drill-down), weekly Net GMV and night share trend, Day vs Night summary table.
2. **Experiment Readout**: free delivery vs control night orders per assigned user and lift, Welch t-test with 95% confidence interval, conversion / AOV / margin comparison, weekly novelty chart.
3. **12 Questions Summary**: all 12 assignment questions with verified answers (Q10 and Q11 pending the raw orders file).

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud (3 steps)

1. Create a public GitHub repository and upload every file in this folder, keeping the `data/` and `.streamlit/` folders as they are (drag and drop works: **Add file > Upload files**).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **Create app**, pick your repository, branch `main`, and main file `app.py`, then click **Deploy**. After a minute or two you get a public link like `https://<your-app>.streamlit.app`.

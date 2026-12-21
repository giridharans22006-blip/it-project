import os
import sqlite3
from datetime import datetime
from io import BytesIO

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import IsolationForest

try:
    import psutil
except ImportError:
    psutil = None

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(APP_DIR, "data", "IT_Dataset.csv")
DB_PATH = os.path.join(APP_DIR, "database", "monitoring.db")
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

st.set_page_config(page_title="Intelligent IT Infrastructure Monitoring", page_icon="🖥️", layout="wide")
st.title("🖥️ Intelligent IT Infrastructure Monitoring")
st.caption("Infrastructure analytics • Machine-learning anomaly detection • Live local-system metrics")

METRIC_MAP = {
    "CPU Usage (%)": "CPU_USAGE_PERCENT",
    "Memory Usage (%)": "MEMORY_USAGE_PERCENT",
    "Disk Usage (%)": "DISK_USAGE_PERCENT",
    "Network Bandwidth (Mbps)": "NETWORK_BANDWIDTH_MBPS",
    "Response Time (ms)": "RESPONSE_TIME_MS",
    "Packet Loss (%)": "PACKET_LOSS_PERCENT",
    "Latency (ms)": "LATENCY_MS",
    "Jitter (ms)": "JITTER_MS",
    "Threat Score": "THREAT_SCORE",
    "Vulnerability Score": "VULNERABILITY_SCORE",
}

def load_file(file):
    if file is None:
        if os.path.exists(DATA_PATH):
            return pd.read_csv(DATA_PATH)
        return None
    name = file.name.lower()
    if name.endswith(".xlsx"):
        return pd.read_excel(file)
    return pd.read_csv(file)

def clean_data(df):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.drop_duplicates()
    for c in df.columns:
        if df[c].dtype == "object":
            df[c] = df[c].replace(["#VALUE!", "N/A", "NA", "null", "None", ""], np.nan)
    numeric = df.select_dtypes(include="number").columns
    for c in numeric:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())
    return df

def metric_columns(df):
    return [c for c in METRIC_MAP.values() if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]

def run_anomaly_model(df, cols, contamination):
    result = df.copy()
    if len(cols) < 2 or len(result) < 10:
        result["ML_ANOMALY"] = "Insufficient data"
        result["ANOMALY_SCORE"] = np.nan
        return result
    X = result[cols].replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median()).fillna(0)
    model = IsolationForest(n_estimators=150, contamination=contamination, random_state=42)
    pred = model.fit_predict(X)
    score = model.decision_function(X)
    result["ML_ANOMALY"] = np.where(pred == -1, "Anomaly", "Normal")
    result["ANOMALY_SCORE"] = score
    return result

def save_records(df, source):
    try:
        with sqlite3.connect(DB_PATH) as con:
            df.head(5000).to_sql("monitoring_records", con, if_exists="append", index=False)
            pd.DataFrame([{"saved_at": datetime.now().isoformat(), "source": source,
                           "record_count": len(df)}]).to_sql("run_history", con, if_exists="append", index=False)
        return True
    except Exception as e:
        st.warning(f"Database save skipped: {e}")
        return False

def live_snapshot():
    if psutil is None:
        st.error("psutil is not installed. Install requirements.txt and restart.")
        return None
    cpu = psutil.cpu_percent(interval=1)
    mem = psutil.virtual_memory().percent
    disk_path = "C:\\" if os.name == "nt" else "/"
    disk = psutil.disk_usage(disk_path).percent
    net = psutil.net_io_counters()
    return pd.DataFrame([{
        "TIMESTAMP": datetime.now().isoformat(timespec="seconds"),
        "CPU_USAGE_PERCENT": cpu,
        "MEMORY_USAGE_PERCENT": mem,
        "DISK_USAGE_PERCENT": disk,
        "NETWORK_BYTES_SENT": net.bytes_sent,
        "NETWORK_BYTES_RECEIVED": net.bytes_recv,
        "SOURCE": "Local computer (psutil)"
    }])

with st.sidebar:
    st.header("Data & Model")
    upload = st.file_uploader("Upload monitoring data (CSV / Excel)", type=["csv", "xlsx"])
    contamination = st.slider("Expected anomaly fraction", 0.01, 0.20, 0.05, 0.01)
    st.caption("Isolation Forest is unsupervised. Its anomaly labels are model detections, not confirmed security incidents.")
    st.divider()
    st.subheader("Live monitoring")
    st.caption("Collects metrics from the computer running this Streamlit app.")
    capture_live = st.button("Capture live system snapshot", use_container_width=True)

raw = load_file(upload)
if raw is None:
    st.warning("Dataset not found. Place IT_Dataset.csv inside the data folder or upload a CSV/Excel file.")
    st.stop()

df = clean_data(raw)
cols = metric_columns(df)
if not cols:
    st.error("No supported numeric monitoring columns found. Expected fields such as CPU_USAGE_PERCENT or MEMORY_USAGE_PERCENT.")
    st.write("Detected columns:", list(df.columns))
    st.stop()

if capture_live:
    snap = live_snapshot()
    if snap is not None:
        st.session_state["live_snapshot"] = snap
        save_records(snap, "live local snapshot")
        st.success("Live snapshot captured and saved to SQLite.")

with st.spinner("Running Isolation Forest anomaly detection..."):
    analyzed = run_anomaly_model(df, cols, contamination)

if "IS_MALICIOUS" in analyzed.columns:
    analyzed["IS_MALICIOUS"] = pd.to_numeric(analyzed["IS_MALICIOUS"], errors="coerce")
    known_malicious = int((analyzed["IS_MALICIOUS"] == 1).sum())
else:
    known_malicious = None

anomaly_count = int((analyzed["ML_ANOMALY"] == "Anomaly").sum())
normal_count = int((analyzed["ML_ANOMALY"] == "Normal").sum())
c1,c2,c3,c4 = st.columns(4)
c1.metric("Dataset records", f"{len(analyzed):,}")
c2.metric("Normal by ML", f"{normal_count:,}")
c3.metric("Anomalies detected", f"{anomaly_count:,}")
c4.metric("Existing malicious labels", f"{known_malicious:,}" if known_malicious is not None else "Not available")

tabs = st.tabs(["Overview", "Metric Analysis", "Anomaly Detection", "Data Explorer", "Live Snapshot & Reports"])
with tabs[0]:
    st.subheader("Infrastructure overview")
    selected = st.selectbox("Primary metric", cols, format_func=lambda x: next((k for k,v in METRIC_MAP.items() if v==x),x))
    left,right = st.columns(2)
    with left:
        st.plotly_chart(px.histogram(analyzed, x=selected, title=f"Distribution: {selected}", nbins=35), use_container_width=True)
    with right:
        st.plotly_chart(px.box(analyzed, y=selected, title=f"Spread: {selected}"), use_container_width=True)
    if "DEPARTMENT" in analyzed.columns:
        st.plotly_chart(px.histogram(analyzed, x="DEPARTMENT", color="ML_ANOMALY",
                                    title="Records by department and ML status"), use_container_width=True)
    st.write("Metric summary")
    st.dataframe(analyzed[cols].describe().T.rename_axis("Metric"), use_container_width=True)

with tabs[1]:
    st.subheader("Metric analysis")
    metric = st.selectbox("Choose metric to chart", cols, key="metric_tab",
                           format_func=lambda x: next((k for k,v in METRIC_MAP.items() if v==x),x))
    if "TIMESTAMP" in analyzed.columns:
        chart_df = analyzed.copy()
        chart_df["TIMESTAMP"] = pd.to_datetime(chart_df["TIMESTAMP"], errors="coerce")
        chart_df = chart_df.dropna(subset=["TIMESTAMP"]).sort_values("TIMESTAMP").head(5000)
        if len(chart_df):
            st.plotly_chart(px.line(chart_df, x="TIMESTAMP", y=metric, color="ML_ANOMALY",
                                    title=f"{metric} over time"), use_container_width=True)
        else:
            st.info("Timestamp values could not be parsed; showing distribution instead.")
            st.plotly_chart(px.histogram(analyzed, x=metric), use_container_width=True)
    else:
        st.plotly_chart(px.histogram(analyzed, x=metric, color="ML_ANOMALY"), use_container_width=True)
    st.dataframe(analyzed[cols].corr().round(2), use_container_width=True)

with tabs[2]:
    st.subheader("Machine-learning anomaly results")
    st.write("Isolation Forest examines the available numerical metrics and marks unusual combinations.")
    anomalies = analyzed[analyzed["ML_ANOMALY"] == "Anomaly"]
    st.dataframe(anomalies.head(1000), use_container_width=True)
    if len(anomalies):
        st.plotly_chart(px.scatter(analyzed, x=cols[0], y=cols[1], color="ML_ANOMALY",
                                  hover_data=[c for c in ["DEVICE_ID","DEPARTMENT","TIMESTAMP"] if c in analyzed.columns],
                                  title="Normal vs anomalous observations"), use_container_width=True)
    else:
        st.success("No anomalies were flagged in this model run.")

with tabs[3]:
    st.subheader("Cleaned dataset")
    st.caption(f"Loaded {len(raw):,} rows; {len(df):,} rows after duplicate removal.")
    st.dataframe(analyzed, use_container_width=True)
    st.download_button("Download cleaned data + anomaly labels",
                       analyzed.to_csv(index=False).encode("utf-8"),
                       "monitoring_analyzed.csv", "text/csv")

with tabs[4]:
    st.subheader("Live computer snapshot")
    snap = st.session_state.get("live_snapshot")
    if snap is not None:
        st.dataframe(snap, use_container_width=True)
        live_cols = [c for c in ["CPU_USAGE_PERCENT","MEMORY_USAGE_PERCENT","DISK_USAGE_PERCENT"] if c in snap.columns]
        if live_cols:
            st.plotly_chart(px.bar(snap.melt(value_vars=live_cols, var_name="Metric", value_name="Usage"),
                                   x="Metric", y="Usage", title="Current local system usage"), use_container_width=True)
    else:
        st.info("Use the sidebar button to capture current CPU, memory, disk and network counters.")
    st.divider()
    st.subheader("Save / export")
    if st.button("Save current analyzed dataset to SQLite"):
        if save_records(analyzed, "uploaded/default dataset"):
            st.success("Saved dataset records and run history to database/monitoring.db")
    st.download_button("Download anomaly report",
                       analyzed[analyzed["ML_ANOMALY"] == "Anomaly"].to_csv(index=False).encode("utf-8"),
                       "anomaly_report.csv", "text/csv")
    st.download_button("Download full analysis report",
                       analyzed.to_csv(index=False).encode("utf-8"),
                       "infrastructure_analysis.csv", "text/csv")

st.sidebar.success(f"Loaded {len(df):,} rows • {len(cols)} ML features")
st.caption("Academic prototype: anomaly flags indicate statistical outliers. Validate findings before treating them as operational or security alerts.")

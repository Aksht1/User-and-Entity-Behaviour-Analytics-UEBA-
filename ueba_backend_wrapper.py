
from __future__ import annotations

import warnings
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


def _load_csv_safe(path: str) -> pd.DataFrame:
    encodings = ["utf-8", "latin1", "ISO-8859-1", "cp1252"]
    last_exc: Exception | None = None
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
    raise RuntimeError(f"Could not read CSV with common encodings: {last_exc}")


def run_ueba_pipeline(csv_path: str) -> Tuple[pd.DataFrame, Figure, Dict[str, int]]:
    """
    Run the UEBA pipeline on `csv_path` and return (df_model, fig, stats).

    stats keys:
      - total_records
      - dbscan_anomalies
      - iso_anomalies
      - high_risk_anomalies
    """
    # Column names based on your existing scripts
    timestamp_col = "time"
    user_col = "account"
    entity_col = "url"
    ip_col = "IP"
    switch_ip_col = "switchIP"
    port_col = "port"
    vlan_col = "vlan"
    min_samples = 5
    iso_contamination = 0.03

    df = _load_csv_safe(csv_path)

    # Time processing
    df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors="coerce")
    df = df.dropna(subset=[timestamp_col])
    df = df.sort_values(timestamp_col)

    df["hour"] = df[timestamp_col].dt.hour
    df["day_of_week"] = df[timestamp_col].dt.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

    for c in [port_col, vlan_col]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # User behaviour features
    user_stats = (
        df.groupby(user_col)
        .agg(
            {
                entity_col: "nunique",
                port_col: "mean",
                vlan_col: "mean",
            }
        )
        .rename(
            columns={
                entity_col: "unique_entities",
                port_col: "avg_port",
                vlan_col: "avg_vlan",
            }
        )
    )
    df = df.join(user_stats, on=user_col)

    # Frequency encoding
    def freq_encode(col: pd.Series) -> pd.Series:
        vc = col.value_counts()
        return col.map(vc).fillna(0)

    for col in [user_col, entity_col, ip_col, switch_ip_col]:
        df[f"{col}_freq"] = freq_encode(df[col])

    features = [
        port_col,
        vlan_col,
        "hour",
        "day_of_week",
        "is_weekend",
        "avg_port",
        "avg_vlan",
        "unique_entities",
        f"{user_col}_freq",
        f"{entity_col}_freq",
        f"{ip_col}_freq",
        f"{switch_ip_col}_freq",
    ]

    df_model = df.dropna(subset=features)
    if df_model.empty:
        raise RuntimeError("No rows remain after preprocessing; check your data and column names.")

    X = df_model[features].values

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # DBSCAN
    nbrs = NearestNeighbors(n_neighbors=min_samples).fit(X_scaled)
    distances, _ = nbrs.kneighbors(X_scaled)
    eps = float(np.percentile(distances[:, -1], 90))

    db = DBSCAN(eps=eps, min_samples=min_samples)
    db_labels = db.fit_predict(X_scaled)
    df_model["dbscan_anomaly"] = (db_labels == -1).astype(int)

    # Isolation Forest
    iso = IsolationForest(
        n_estimators=200,
        contamination=iso_contamination,
        random_state=42,
    )
    iso.fit(X_scaled)
    df_model["iso_score"] = -iso.decision_function(X_scaled)
    df_model["iso_anomaly"] = (iso.predict(X_scaled) == -1).astype(int)

    # Combined score
    df_model["combined_score"] = (
        0.7 * df_model["iso_score"]
        + 0.3 * df_model["dbscan_anomaly"] * df_model["iso_score"].max()
    )

    # Time-series figure
    fig = plt.Figure(figsize=(8, 3.5), dpi=100)
    ax = fig.add_subplot(111)
    ax.plot(
        df_model[timestamp_col],
        df_model["iso_score"],
        label="Isolation Forest Score",
        linewidth=1.6,
        color="orange",
    )
    ax.plot(
        df_model[timestamp_col],
        df_model["combined_score"],
        label="Combined Anomaly Score (DBSCAN + IF)",
        linewidth=1.6,
        color="blue",
    )
    high_anom = df_model["combined_score"] > df_model["combined_score"].quantile(0.95)
    ax.scatter(
        df_model.loc[high_anom, timestamp_col],
        df_model.loc[high_anom, "combined_score"],
        color="red",
        s=18,
        label="High-Risk Events",
    )
    ax.set_title("UEBA Combined Anomaly Detection (Linear Time-Series View)")
    ax.set_xlabel("Time")
    ax.set_ylabel("Anomaly Score")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)
    fig.tight_layout()

    stats: Dict[str, int] = {
        "total_records": int(len(df_model)),
        "dbscan_anomalies": int(df_model["dbscan_anomaly"].sum()),
        "iso_anomalies": int(df_model["iso_anomaly"].sum()),
        "high_risk_anomalies": int(high_anom.sum()),
    }

    return df_model, fig, stats



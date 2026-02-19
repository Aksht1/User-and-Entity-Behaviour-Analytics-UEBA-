
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt


FILE_PATH = "A_test_data.csv"
OUTPUT_CSV = "ueba_combined_results.csv"

TIMESTAMP_COL = "time"
USER_COL = "account"
ENTITY_COL = "url"
IP_COL = "IP"
SWITCH_IP_COL = "switchIP"
PORT_COL = "port"
VLAN_COL = "vlan"

ISO_TREES = 100        
DBSCAN_MIN_SAMPLES = 5
SAMPLE_FRAC = 0.7      


def run_ueba_backend(file_path=FILE_PATH):
  
    encodings = ["utf-8", "latin1", "ISO-8859-1", "cp1252"]
    df = None
    for enc in encodings:
        try:
            df = pd.read_csv(file_path, encoding=enc)
            break
        except:
            pass

    if df is None:
        raise RuntimeError("CSV loading failed")

    if SAMPLE_FRAC < 1.0:
        df = df.sample(frac=SAMPLE_FRAC, random_state=42)


    df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL], errors="coerce")
    df = df.dropna(subset=[TIMESTAMP_COL]).sort_values(TIMESTAMP_COL)

    df["hour"] = df[TIMESTAMP_COL].dt.hour
    df["day_of_week"] = df[TIMESTAMP_COL].dt.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

    for c in [PORT_COL, VLAN_COL]:
        df[c] = pd.to_numeric(df[c], errors="coerce")


    user_stats = df.groupby(USER_COL).agg({
        ENTITY_COL: "nunique",
        PORT_COL: "mean",
        VLAN_COL: "mean"
    }).rename(columns={
        ENTITY_COL: "unique_entities",
        PORT_COL: "avg_port",
        VLAN_COL: "avg_vlan"
    })

    df = df.join(user_stats, on=USER_COL)


    def freq_encode(col):
        vc = col.value_counts()
        return col.map(vc).fillna(0)

    for col in [USER_COL, ENTITY_COL, IP_COL, SWITCH_IP_COL]:
        df[f"{col}_freq"] = freq_encode(df[col])


    features = [
        PORT_COL, VLAN_COL, "hour", "day_of_week", "is_weekend",
        "avg_port", "avg_vlan", "unique_entities",
        f"{USER_COL}_freq", f"{ENTITY_COL}_freq",
        f"{IP_COL}_freq", f"{SWITCH_IP_COL}_freq"
    ]

    df_model = df.dropna(subset=features)
    X = df_model[features].values


    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)


    nbrs = NearestNeighbors(n_neighbors=DBSCAN_MIN_SAMPLES).fit(X_scaled)
    distances, _ = nbrs.kneighbors(X_scaled)
    eps = np.percentile(distances[:, -1], 90)

    db = DBSCAN(eps=eps, min_samples=DBSCAN_MIN_SAMPLES)
    db_labels = db.fit_predict(X_scaled)
    df_model["dbscan_anomaly"] = (db_labels == -1).astype(int)


    iso = IsolationForest(
        n_estimators=ISO_TREES,
        contamination=0.03,
        random_state=42,
        n_jobs=-1           
    )
    iso.fit(X_scaled)

    df_model["iso_score"] = -iso.decision_function(X_scaled)
    df_model["iso_anomaly"] = (iso.predict(X_scaled) == -1).astype(int)

  
    df_model["combined_score"] = (
        0.7 * df_model["iso_score"] +
        0.3 * df_model["dbscan_anomaly"] * df_model["iso_score"].max()
    )


    df_model.to_csv(OUTPUT_CSV, index=False)


    summary = {
        "total_records": len(df_model),
        "dbscan_anomalies": int(df_model["dbscan_anomaly"].sum()),
        "iso_anomalies": int(df_model["iso_anomaly"].sum())
    }

    return df_model, summary



if __name__ == "__main__":
    df_out, stats = run_ueba_backend(FILE_PATH)
    print("Backend run complete")
    print(stats)

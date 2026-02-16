import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


# =========================
# 1. Title
# =========================
st.title("Network Traffic Anomaly Detection")
st.write("Isolation Forest on Network Flow Features")

# =========================
# 2. Upload dataset
# =========================
uploaded_file = st.file_uploader(
    "Upload Network Traffic CSV",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Please upload a network traffic dataset.")
    st.stop()

df = pd.read_csv(uploaded_file)

st.write("Raw dataset shape:", df.shape)

# =========================
# 3. Auto-select numeric features
# =========================
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna()

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

if len(numeric_cols) < 2:
    st.error("Dataset needs numeric features.")
    st.stop()

selected_features = st.multiselect(
    "Select features for anomaly detection",
    numeric_cols,
    default=numeric_cols[:4]
)

X = df[selected_features]

# =========================
# 4. Scaling
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================
# 5. Model
# =========================
contamination = st.slider(
    "Expected anomaly proportion",
    0.001, 0.2, 0.05, 0.001
)

model = IsolationForest(
    n_estimators=200,
    contamination=contamination,
    random_state=42
)

model.fit(X_scaled)
pred = model.predict(X_scaled)

df["anomaly"] = pred

normal = df[df["anomaly"] == 1]
anomaly = df[df["anomaly"] == -1]

# =========================
# 6. Summary
# =========================
st.subheader("Detection Summary")
st.write("Normal flows:", len(normal))
st.write("Anomalous flows:", len(anomaly))

# =========================
# 7. Visualization
# =========================
st.subheader("Feature Visualization")

if len(selected_features) >= 2:
    f1, f2 = selected_features[:2]

    fig, ax = plt.subplots(figsize=(6, 5))

    ax.scatter(
        normal[f1],
        normal[f2],
        color="blue",
        alpha=0.5,
        s=15,
        label="Normal"
    )

    ax.scatter(
        anomaly[f1],
        anomaly[f2],
        color="red",
        alpha=0.9,
        s=30,
        marker="x",
        label="Anomaly"
    )

    ax.set_xlabel(f1)
    ax.set_ylabel(f2)
    ax.set_title(f"{f1} vs {f2}")
    ax.legend()
    ax.grid(True, alpha=0.3)

    st.pyplot(fig)

# =========================
# 8. Show anomalies
# =========================
if st.checkbox("Show detected anomalies"):
    st.dataframe(anomaly.head(200))

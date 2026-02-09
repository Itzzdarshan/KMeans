import pandas as pd
import numpy as np
import joblib
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# 1. Load your dataset 
# (Assuming the Mall_Customers dataset based on your feature names)
url = "Mall_Customers.csv"
df = pd.read_csv(url)

# 2. Select Features
# Based on your app code, we use Annual Income and Spending Score
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# 3. Scaling
# Important for K-Means as it relies on Euclidean distance
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Train Model
# Based on your personas (0-4), we set n_clusters=5
kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42)
kmeans.fit(X_scaled)

# 5. Save Assets
joblib.dump(kmeans, "Kmeans_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("✅ Model and Scaler saved successfully as .pkl files!")
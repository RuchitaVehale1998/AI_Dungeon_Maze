# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture as GMM
from sklearn.preprocessing import StandardScaler

import os
file_path = os.path.join(os.path.dirname(__file__), "Dungeon Sensor Stats Part C.csv")
sensor_stats = pd.read_csv(file_path)

# Step 1: Select relevant features for clustering
features = ['intelligence', 'stench', 'sound', 'heat', 'height', 'weight', 'strength']
sensor_stats_filtered = sensor_stats.dropna(subset=features)  # Remove rows with missing values

# Step 2: Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(sensor_stats_filtered[features])

# Step 3: Apply PCA for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Step 4: Fit GMM with 3 clusters (Friend, Neutral, Evil)
gmm = GMM(n_components=3, random_state=42)
gmm_labels = gmm.fit_predict(X_pca)

# Step 5: Assign cluster labels to dataset
sensor_stats_filtered['Cluster'] = gmm_labels

# Define race classification mapping
race_to_category = {
    'halfling': 'Friend',
    'human': 'Neutral',
    'orc': 'Evil', 
    'lizard': 'Evil', 
    'wingedbat': 'Evil'
}

# Map the true race labels to categories
sensor_stats_filtered['Category'] = sensor_stats_filtered['race'].map(race_to_category).fillna('Unknown')

# Step 6: Count the distribution of clusters
cluster_counts = sensor_stats_filtered['Cluster'].value_counts().sort_index()

# Step 7: Compare clusters with true categories
cluster_vs_category = pd.crosstab(sensor_stats_filtered['Cluster'], sensor_stats_filtered['Category'])

# Display results
print("\nNumber of samples in each cluster:")
print(cluster_counts)

print("\nComparison of Clusters with True Categories:")
print(cluster_vs_category)

# Step 8: Visualize the Cluster Distribution
plt.figure(figsize=(10, 6))
cluster_vs_category.plot(kind="bar", stacked=True, colormap="viridis")
plt.title("Distribution of True Categories within Clusters")
plt.xlabel("GMM Clusters")
plt.ylabel("Number of Samples")
plt.legend(title="Assigned Category")
plt.show()

# Step 9: Visualize the GMM Clusters in PCA Space
plt.figure(figsize=(8, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=gmm_labels, palette="viridis", s=60)
plt.scatter(gmm.means_[:, 0], gmm.means_[:, 1], c='red', s=100, marker='*', label="Cluster Centers")
plt.title("GMM Clustering on PCA-reduced Sensor Stats")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend(title="Cluster")
plt.show()

# Step 10: Plot AIC and BIC for different numbers of components
n_components_range = range(1, 11)
aics = []
bics = []

for n_components in n_components_range:
    gmm = GMM(n_components=n_components, random_state=42)
    gmm.fit(X_pca)
    aics.append(gmm.aic(X_pca))
    bics.append(gmm.bic(X_pca))

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.plot(n_components_range, aics, marker='o', label='AIC')
plt.title('AIC for different numbers of components')
plt.xlabel('Number of components')
plt.ylabel('AIC')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(n_components_range, bics, marker='o', label='BIC')
plt.title('BIC for different numbers of components')
plt.xlabel('Number of components')
plt.ylabel('BIC')
plt.legend()

plt.tight_layout()
plt.show()
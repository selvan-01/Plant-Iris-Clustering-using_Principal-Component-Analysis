# ==========================================================
# 🌿 Plant Iris Clustering using Principal Component Analysis (PCA)
# ==========================================================

# Import required libraries
from sklearn import datasets
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# ----------------------------------------------------------
# 📂 Load the Iris Dataset
# ----------------------------------------------------------
dataset = datasets.load_iris()

# ----------------------------------------------------------
# 📊 Dataset Segregation (Features & Labels)
# ----------------------------------------------------------
X = dataset.data          # Feature data (sepal length, width, etc.)
y = dataset.target        # Target labels (0, 1, 2)
names = dataset.target_names  # Species names (setosa, versicolor, virginica)

# ----------------------------------------------------------
# ⚙️ Apply PCA (Dimensionality Reduction)
# ----------------------------------------------------------
# Reduce dataset to 2 principal components for visualization
pca_model = PCA(n_components=2)
X_pca = pca_model.fit(X).transform(X)

# ----------------------------------------------------------
# 📈 Visualizing the PCA Result (Cluster-like Separation)
# ----------------------------------------------------------
plt.figure(figsize=(8, 6))  # Set medium size for better visibility

# Define colors for each class
colors = ['red', 'green', 'orange']

# Plot each class separately
for color, i, target_name in zip(colors, [0, 1, 2], names):
    plt.scatter(
        X_pca[y == i, 0],   # First principal component
        X_pca[y == i, 1],   # Second principal component
        color=color,
        lw=2,
        label=target_name
    )

# ----------------------------------------------------------
# 🏷️ Graph Details
# ----------------------------------------------------------
plt.title('Iris Clustering using PCA')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend()
plt.grid(True)

# ----------------------------------------------------------
# 🚀 Display the Plot
# ----------------------------------------------------------
plt.show()
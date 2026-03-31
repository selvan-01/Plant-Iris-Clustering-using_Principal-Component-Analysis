# ==========================================================
# 🌿 Iris Clustering using PCA - Streamlit Web App
# ==========================================================

# Import libraries
import streamlit as st
from sklearn import datasets
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# ----------------------------------------------------------
# 🎯 App Title & Description
# ----------------------------------------------------------
st.set_page_config(page_title="Iris PCA Clustering", layout="centered")

st.title("🌿 Iris Clustering using PCA")
st.write(
    "This app demonstrates dimensionality reduction using Principal Component Analysis (PCA) "
    "on the Iris dataset and visualizes cluster-like patterns."
)

# ----------------------------------------------------------
# 📂 Load Dataset
# ----------------------------------------------------------
dataset = datasets.load_iris()
X = dataset.data
y = dataset.target
names = dataset.target_names

# ----------------------------------------------------------
# ⚙️ PCA Transformation
# ----------------------------------------------------------
n_components = st.slider("Select Number of PCA Components", 2, 4, 2)

pca_model = PCA(n_components=n_components)
X_pca = pca_model.fit(X).transform(X)

# ----------------------------------------------------------
# 📊 Show Dataset Info
# ----------------------------------------------------------
if st.checkbox("Show Dataset Details"):
    st.write("### Feature Names:", dataset.feature_names)
    st.write("### Target Names:", dataset.target_names)
    st.write("### Shape of Dataset:", X.shape)

# ----------------------------------------------------------
# 📈 Visualization
# ----------------------------------------------------------
st.subheader("📊 PCA Visualization")

if n_components >= 2:
    fig, ax = plt.subplots(figsize=(6, 4))

    colors = ['red', 'green', 'orange']

    for color, i, target_name in zip(colors, [0, 1, 2], names):
        ax.scatter(
            X_pca[y == i, 0],
            X_pca[y == i, 1],
            color=color,
            label=target_name
        )

    ax.set_title("Iris Clustering using PCA")
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.legend()
    ax.grid(True)

    st.pyplot(fig)
else:
    st.warning("Please select at least 2 components to visualize.")

# ----------------------------------------------------------
# 📊 Explained Variance
# ----------------------------------------------------------
st.subheader("📉 Explained Variance Ratio")

st.write("This shows how much information each component retains:")

variance = pca_model.explained_variance_ratio_

for i, v in enumerate(variance):
    st.write(f"Component {i+1}: {v:.2f}")

# ----------------------------------------------------------
# 🚀 Footer
# ----------------------------------------------------------
st.success("✅ PCA applied successfully! Explore how dimensionality affects visualization.")
import os
import logging
from pathlib import Path

import cupy as cp
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer
from cuml.decomposition import PCA
from cuml.cluster import KMeans

from huggingface_hub import login

from dotenv import load_dotenv

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

load_dotenv()

# The embedding model I'm using is a gated model so login is needed
logger.info("Logging into Hugging Face...")
login(os.getenv('HF_TOKEN'))

# 1. Loading + Embedding datasets
logger.info("Loading embedding model...")
embedding_model = SentenceTransformer("google/embeddinggemma-300m")

logger.info("Loading and embedding AAPL data...")
aapl_path = Path("./Data/bsky_aapl.csv")
aapl_df = pd.read_csv(aapl_path)
aapl_embeddings = embedding_model.encode(aapl_df["text"].astype(str).tolist())
logger.info(f"AAPL embeddings shape: {aapl_embeddings.shape}")

logger.info("Loading and embedding MSFT data...")
msft_path = Path("./Data/bsky_msft.csv")
msft_df = pd.read_csv(msft_path)
msft_embeddings = embedding_model.encode(msft_df["text"].astype(str).tolist())
logger.info(f"MSFT embeddings shape: {msft_embeddings.shape}")

# Stack data for joint quantization
logger.info("Stacking data for joint quantization...")
all_data = np.vstack([aapl_embeddings, msft_embeddings])

# 2. Dimensionality Reduction (PCA)
# Keeping enough components to explain 90-95% variance is usually good,
# or a fixed number like 50-100 for text embeddings.
logger.info("Performing PCA dimensionality reduction...")
pca_model = PCA(n_components=50)
embedding_gpu = pca_model.fit_transform(all_data)

# 3. Quantization (K-Means)
# The paper defines P and Q as discrete distributions over 'k' clusters.
# k=500 is a standard default in the official MAUVE implementation.
# The official library actually runs the clustering multiple times and then selects the best one
logger.info("Performing K-Means quantization...")
k_clusters = 500
kmeans_model = KMeans(n_clusters=k_clusters, random_state=42)
#all_labels = kmeans_model.fit_predict(embedding_gpu)

labels_gpu = cp.asarray(kmeans_model.fit_predict(embedding_gpu))

# Split labels back into P (AAPL) and Q (MSFT)
#aapl_labels = all_labels[:len(aapl_df)]
#msft_labels = all_labels[len(aapl_df):]

aapl_labels = labels_gpu[:len(aapl_df)]
msft_labels = labels_gpu[len(aapl_df):]

# 4. Compute Discrete Distributions P(c) and Q(c)
# We count how many points fell into each cluster 'c' and normalize.
# We must ensure all clusters 0..k-1 exist in the index, even if count is 0.
# Use bincount for ultra-fast histogramming on integer labels
# minlength ensures we get a count for every cluster 0..k-1

logger.info("Computing discrete distributions P(c) and Q(c)...")
P_counts = cp.bincount(aapl_labels, minlength=k_clusters)
Q_counts = cp.bincount(msft_labels, minlength=k_clusters)

# Normalize to get probabilities (P and Q vectors)
P_probs = P_counts / cp.sum(P_counts)
Q_probs = Q_counts / cp.sum(Q_counts)

# 5. Vectorized Divergence Curve Calculation
# P shape: (K, 1)
# Q shape: (K, 1)
# lambda shape: (1, L)
# R result shape: (K, L)

logger.info("Calculating divergence curve...")
num_points = 100
ld_series = cp.linspace(0.001, 0.999, num_points) # Shape (100,)

# Reshape for broadcasting
P_col = P_probs[:, None]  # Shape (k_clusters, 1)
Q_col = Q_probs[:, None]  # Shape (k_clusters, 1)
ld_row = ld_series[None, :] # Shape (1, 100)

# Calculate Mixture Distribution R for all lambdas at once
# R_matrix[k, l] is the probability of cluster k at lambda l
R_matrix = (P_col * ld_row) + (Q_col * (1 - ld_row))

# Compute KL Divergences
# use a safe log function or masking to handle 0 probabilities
# KL(P|R) = sum_k ( P(k) * log(P(k) / R(k, l)) )
# Note: If P(k) is 0, the contribution is 0.

def safe_kl_sum(p_col, r_mat):
    # p_col is (K, 1). We need a 1D mask (K,) to select rows.
    # p_col[:, 0] extracts the column as a 1D array.
    mask = (p_col[:, 0] > 1e-10)

    # Filter P and R
    # p_col[mask] returns (M, 1) where M is the count of valid clusters
    p_safe = p_col[mask]

    # r_mat[mask, :] returns (M, L)
    r_safe = r_mat[mask, :]

    # Calculate KL
    # (M, 1) / (M, L) broadcasts correctly to (M, L)
    term = p_safe * cp.log(p_safe / r_safe)

    return cp.sum(term, axis=0)


kl_p_r = safe_kl_sum(P_col, R_matrix) # Type II errors (Vector of size 100)
kl_q_r = safe_kl_sum(Q_col, R_matrix) # Type I errors (Vector of size 100)


# Convert to curve coordinates
# Equation (1) in paper: C(P,Q) = ( exp(-c * KL(Q|R)), exp(-c * KL(P|R)) )
c = 5.0
x_vals = cp.exp(-c * kl_q_r)
y_vals = cp.exp(-c * kl_p_r)

# Add (0,0) point for integration closure
x_vals = cp.concatenate([cp.array([0.0]), x_vals])
y_vals = cp.concatenate([cp.array([0.0]), y_vals])

# 6. Integration (GPU)
logger.info("Performing integration to compute MAUVE score...")
# Sort points by x-axis for trapezoidal rule
sort_idx = cp.argsort(x_vals)
x_sorted = x_vals[sort_idx]
y_sorted = y_vals[sort_idx]

# Compute Area Under Curve
mauve_score = cp.trapz(y_sorted, x_sorted)

# Move result to CPU for printing
logger.info(f"MAUVE Score: {mauve_score.item():.4f}")

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
import faiss
import os
import gc

print("--- Starting One-Time Artifact Generation ---")

# -------------------------------------------------------------------------
# 1. ABSOLUTE PROJECT ROOT + ARTIFACT PATH FIX  (WORKS EVERYWHERE)
# -------------------------------------------------------------------------
CURRENT_FILE = os.path.abspath(__file__)              # /project/src/generate_lookup_artifacts.py
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_FILE, "..", ".."))
ARTIFACT_PATH = os.path.join(PROJECT_ROOT, "artifacts")

print(f"PROJECT_ROOT: {PROJECT_ROOT}")
print(f"Using ARTIFACT_PATH: {ARTIFACT_PATH}")

# Load saved GNN-smoothed features preview if needed
gnn_features_path = os.path.join(ARTIFACT_PATH, 'gnn_smoothed_features_all.npy')
print(f"Checking features file: {gnn_features_path}")

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")


# -------------------------------------------------------------------------
# 2. GNN MODEL DEFINITIONS
# -------------------------------------------------------------------------
class SparseGCNLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.bias = nn.Parameter(torch.FloatTensor(out_features))
        self.reset_parameters()
    
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)
    
    def forward(self, x, adj):
        support = torch.mm(x, self.weight)
        output = torch.sparse.mm(adj.to(torch.float32), support.to(torch.float32))
        return output + self.bias


class GCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.2):
        super().__init__()
        self.gc1 = SparseGCNLayer(in_dim, hidden_dim)
        self.gc2 = SparseGCNLayer(hidden_dim, out_dim)
        self.dropout = dropout
    
    def forward(self, x, adj):
        x = F.relu(self.gc1(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.gc2(x, adj)
        return x


class GCNPricePredictor(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_layers=2, dropout=0.2):
        super().__init__()
        self.gcn = GCN(in_dim, hidden_dim, hidden_dim, dropout)
        self.price_head = nn.Linear(hidden_dim, 1)
    
    def forward(self, x, adj):
        smoothed = self.gcn(x, adj)
        price = self.price_head(smoothed)
        return smoothed, price.squeeze()


def scipy_to_torch_sparse(sparse_mx):
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse_coo_tensor(indices, values, shape)


# -------------------------------------------------------------------------
# MAIN EXECUTION
# -------------------------------------------------------------------------
try:
    # --- 3. LOAD CLIP EMBEDDINGS ---
    print("Loading train/test CLIP embeddings...")
    train_data = np.load(os.path.join(ARTIFACT_PATH, "train_clip_embeddings.npz"))
    test_data = np.load(os.path.join(ARTIFACT_PATH, "test_clip_embeddings.npz"))

    train_image = train_data["image_embeddings"].astype(np.float32)
    train_text = train_data["text_embeddings"].astype(np.float32)
    test_image = test_data["image_embeddings"].astype(np.float32)
    test_text = test_data["text_embeddings"].astype(np.float32)

    print("Combining and averaging embeddings...")
    train_combined = 0.5 * train_image + 0.5 * train_text
    test_combined = 0.5 * test_image + 0.5 * test_text

    all_embeddings = np.vstack([train_combined, test_combined])
    embedding_dim = all_embeddings.shape[1]

    # Normalize
    print("Normalizing combined embeddings...")
    norms = np.linalg.norm(all_embeddings, axis=1, keepdims=True)
    all_embeddings = all_embeddings / (norms + 1e-8)

    # Save averaged embeddings
    np.save(os.path.join(ARTIFACT_PATH, "clip_embeddings_avg_all.npy"), all_embeddings)
    print("✅ Saved clip_embeddings_avg_all.npy")

    # --- 4. BUILD FAISS INDEX ---
    print("Building FAISS index...")
    index = faiss.IndexFlatIP(embedding_dim)
    index.add(all_embeddings.astype(np.float32))
    faiss.write_index(index, os.path.join(ARTIFACT_PATH, "knn.index"))
    print("✅ Saved knn.index")

    # cleanup memory
    del index
    gc.collect()

    # --- 5. LOAD GNN MODEL ---
    print("Loading GNN model...")
    model_path = os.path.join(ARTIFACT_PATH, "best_gcn.pt")

    model = GCNPricePredictor(
        in_dim=embedding_dim,
        hidden_dim=256,
        num_layers=2,
        dropout=0.2
    ).to(DEVICE)

    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    # --- 6. LOAD ADJACENCY MATRIX ---
    adj_path = os.path.join(ARTIFACT_PATH, "adj_normalized.npz")
    adj_normalized = sp.load_npz(adj_path)
    adj_torch = scipy_to_torch_sparse(adj_normalized).to(DEVICE)

    features = torch.FloatTensor(all_embeddings).to(DEVICE)

    # --- 7. RUN GNN ---
    print("Running GNN to generate smoothed features...")
    with torch.no_grad():
        smoothed, _ = model(features, adj_torch)
        smoothed_np = smoothed.cpu().numpy()

    # --- 8. SAVE SMOOTHED FEATURES ---
    np.save(os.path.join(ARTIFACT_PATH, "gnn_smoothed_features_all.npy"), smoothed_np)
    print("✅ Saved gnn_smoothed_features_all.npy")
    print("\n✔✔✔ Artifact generation completed successfully!")

except FileNotFoundError as e:
    print(f"\n❌ FILE NOT FOUND: {e.filename}")
    print("Check that all required files exist inside /artifacts/")
except Exception as e:
    print(f"\n❌ ERROR: {e}")

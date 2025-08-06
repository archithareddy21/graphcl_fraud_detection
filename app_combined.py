import streamlit as st
import torch
import pandas as pd
from torch_geometric.loader import DataLoader
from model_graphcl import GraphCLModel
from graph_utils import TransactionGraphDataset
from detect import FraudClassifier, LabeledTransactionDataset
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

st.set_page_config(layout="wide")
st.title("GraphCL Fraud Detection Dashboard")

# -------------------------------------------------------------------
# Caching model loads
# -------------------------------------------------------------------
@st.cache_resource
def load_encoder(encoder_path, in_dim, hidden_dim, proj_dim):
    enc = GraphCLModel(in_dim, hidden_dim, proj_dim)
    enc.load_state_dict(torch.load(encoder_path, map_location="cpu"))
    enc.eval()
    return enc

@st.cache_resource
def load_supervised(encoder_path, classifier_path, in_dim, hidden_dim, proj_dim):
    enc = load_encoder(encoder_path, in_dim, hidden_dim, proj_dim)
    clf = FraudClassifier(enc, hidden_dim)
    clf.load_state_dict(torch.load(classifier_path, map_location="cpu"))
    clf.eval()
    return enc, clf

# -------------------------------------------------------------------
# Tabs for Unsupervised vs Supervised
# -------------------------------------------------------------------
tab1, tab2 = st.tabs(["🔍 Unsupervised", "✅ Supervised"])

# -----------------------
# Tab 1: Unsupervised
# -----------------------
with tab1:
    st.header("Unsupervised Anomaly Scores & Embeddings")
    uploaded = st.file_uploader("Upload transactions_unlabeled.csv", type="csv", key="unsup")
    if uploaded:
        # Slider for threshold
        threshold = st.slider("Anomaly threshold", 0.0, 1.0, 0.1, step=0.01)

        # Build dataset & loader
        ds = TransactionGraphDataset(csv_path=uploaded, augmentations={})
        loader = DataLoader(ds, batch_size=1, shuffle=False)

        # Load encoder
        enc = load_encoder("graphcl_model.pt", in_dim=1, hidden_dim=128, proj_dim=64)

        # Collect embeddings and compute scores
        embs, scores = [], []
        for i, (data1, _) in enumerate(loader):
            if i >= 100:
                break
            with torch.no_grad():
                data1 = data1.to("cpu")
                z = enc(data1.x, data1.edge_index, data1.batch)
                embs.append(z.mean(dim=0).numpy())
                scores.append(z.norm(dim=1).mean().item())

        df = pd.DataFrame(embs, columns=[f"d{i}" for i in range(len(embs[0]))])
        df['score'] = scores

        # t-SNE projection
        tsne = TSNE(n_components=2, random_state=42)
        coords = tsne.fit_transform(df.drop(columns='score'))
        df['x'], df['y'] = coords[:,0], coords[:,1]

        # Scatter plot colored by score
        fig, ax = plt.subplots()
        sc = ax.scatter(df['x'], df['y'], c=df['score'], cmap='viridis', vmin=0, vmax=max(scores))
        ax.set_title('t-SNE of GraphCL Embeddings (colored by anomaly score)')
        plt.colorbar(sc, ax=ax, label='Anomaly Score')
        st.pyplot(fig)

        # Bar chart of flagged anomalies
        flagged = len([s for s in scores[:20] if s > threshold])
        st.subheader("Anomaly Counts Above Threshold")
        st.write(f"{flagged} of first 20 exceed threshold {threshold}")

# -----------------------
# Tab 2: Supervised
# -----------------------
with tab2:
    st.header("Supervised Fraud Probabilities & Embeddings")
    uploaded2 = st.file_uploader("Upload transactions_labeled.csv", type="csv", key="sup")
    if uploaded2:
        # Slider for probability threshold
        pth = st.slider("Probability threshold", 0.0, 1.0, 0.5, step=0.01)

        # Build dataset & loader
        ds2 = LabeledTransactionDataset(csv_path=uploaded2)
        loader2 = DataLoader(ds2, batch_size=1, shuffle=False)

        # Infer feature dim from first graph
        sample = ds2[0]
        in_dim2 = sample.x.shape[1]

        # Load models
        enc2, clf2 = load_supervised(
            "graphcl_model.pt",
            "fraud_classifier.pt",
            in_dim2,
            hidden_dim=128,
            proj_dim=64
        )

        # Collect embeddings, probs, labels
        embs2, probs, y_true = [], [], []
        for i, data in enumerate(loader2):
            if i >= 100:
                break
            data = data.to("cpu")
            with torch.no_grad():
                z = enc2(data.x, data.edge_index, data.batch)
                embs2.append(z.mean(dim=0).numpy())
                logit = clf2(data.x, data.edge_index, data.batch)
                prob = torch.softmax(logit, dim=1)[0,1].item()
                probs.append(prob)
                y_true.append(int(data.y.item()))

        df2 = pd.DataFrame(embs2, columns=[f"d{i}" for i in range(len(embs2[0]))])
        df2['prob'] = probs
        df2['y'] = y_true

        # t-SNE projection
        tsne2 = TSNE(n_components=2, random_state=42)
        coords2 = tsne2.fit_transform(df2.drop(columns=['prob','y']))
        df2['x'], df2['y'] = coords2[:,0], coords2[:,1]

        # Scatter colored by true label
        fig2, ax2 = plt.subplots()
        scatter = ax2.scatter(df2['x'], df2['y'], c=df2['y'], cmap='coolwarm')
        ax2.set_title('t-SNE Embeddings Colored by True Label')
        plt.colorbar(scatter, ax=ax2, label='True Label')
        st.pyplot(fig2)

        # Scatter colored by probability
        fig3, ax3 = plt.subplots()
        sc3 = ax3.scatter(df2['x'], df2['y'], c=df2['prob'], cmap='viridis', vmin=0, vmax=1)
        ax3.set_title('t-SNE Embeddings Colored by Predicted Fraud Probability')
        plt.colorbar(sc3, ax=ax3, label='Fraud Probability')
        st.pyplot(fig3)

        # Count above probability threshold
        st.subheader("Flagged by Probability Threshold")
        flagged2 = sum(p > pth for p in probs[:20])
        st.write(f"{flagged2} of first 20 exceed threshold {pth}")


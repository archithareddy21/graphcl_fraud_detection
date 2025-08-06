import streamlit as st
import torch
from torch_geometric.loader import DataLoader
from model_graphcl import GraphCLModel
from graph_utils import TransactionGraphDataset

st.title("Unsupervised Fraud Anomaly Scores")

st.markdown("""
Upload your **transactions_unlabeled.csv** 
""")

uploaded = st.file_uploader("Upload transactions_unlabeled.csv", type="csv")
if uploaded:
    # 1. Build dataset & loader
    ds = TransactionGraphDataset(
        csv_path=uploaded,
        augmentations={}  # use default or tweak drop_prob / noise_std if you like
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False)

    # 2. Load pretrained encoder
    #    (ensure graphcl_model.pt is in your cwd)
    encoder = GraphCLModel(in_channels=1, hidden_dim=128, proj_dim=64)
    encoder.load_state_dict(torch.load("graphcl_model.pt", map_location="cpu"))
    encoder.eval()

    # 3. Compute an “anomaly” score per account
    #    Here: use the average L2 norm of the projection vector as a proxy
    scores = []
    for i, (data1, _) in enumerate(loader):
        if i >= 20:  # limit to first 20 accounts for speed
            break
        data1 = data1.to("cpu")
        with torch.no_grad():
            z = encoder(data1.x, data1.edge_index, data1.batch)
            scores.append(z.norm(dim=1).mean().item())

    # 4. Display
    st.write("### Anomaly Scores for First 20 Accounts")
    st.bar_chart(scores)
    st.write("Higher values may indicate outliers/fraud.")

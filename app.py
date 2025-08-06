import streamlit as st
import torch
from torch_geometric.loader import DataLoader
from model_graphcl import GraphCLModel
from detect import FraudClassifier, LabeledTransactionDataset

st.title('GraphCL Fraud Detection Demo')

@st.cache_resource
def load_models(encoder_path, classifier_path, in_dim, hidden_dim, proj_dim):
    graphcl = GraphCLModel(in_dim, hidden_dim, proj_dim)
    graphcl.load_state_dict(torch.load(encoder_path))
    clf = FraudClassifier(graphcl, hidden_dim)
    clf.load_state_dict(torch.load(classifier_path))
    return graphcl, clf

uploaded = st.file_uploader('Upload transactions_labeled.csv', type='csv')
if uploaded:
    # Build dataset and loader
    ds = LabeledTransactionDataset(uploaded)
    loader = DataLoader(ds, batch_size=1, shuffle=False)

    # Infer feature dimension
    sample = ds[0]
    in_dim = sample.x.shape[1]

    # Load pretrained models
    graphcl, clf = load_models(
        encoder_path='graphcl_model.pt',
        classifier_path='fraud_classifier.pt',
        in_dim=in_dim,
        hidden_dim=128,
        proj_dim=64
    )

    # Collect predictions for first 10 graphs
    probs = []
    y_true = []
    for i, data in enumerate(loader):
        if i >= 10:
            break
        data = data.to('cpu')
        logits = clf(data.x, data.edge_index, data.batch)
        prob = torch.softmax(logits, dim=1)[0, 1].item()
        probs.append(prob)
        y_true.append(int(data.y.item()))

    # Display results
    st.write('### Fraud Probabilities for First 10 Accounts')
    st.bar_chart(probs)
    st.write('Predicted probabilities:', probs)
    st.write('True labels:', y_true)


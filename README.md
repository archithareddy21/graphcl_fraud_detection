# GraphCL Fraud Detection

**Overview**
This project implements a self-supervised graph contrastive learning pipeline (GraphCL) for transaction fraud detection. It consists of:

1. **Pretraining**: Learn node embeddings via contrastive loss on ego-graphs from transaction data.
2. **Classifier**: Fine-tune a simple classifier on top of pretrained embeddings.
3. **Demo**: Streamlit app showing fraud probability per account.

**Structure**
- `graph_utils.py`: Builds ego-graphs and augmentations.
- `model_graphcl.py`: GCN encoder + projection head.
- `train_graphcl.py`: Contrastive pretraining loop.
- `detect.py`: Downstream classifier training.
- `app.py`: Streamlit dashboard.

**Usage**
```bash
pip install -r requirements.txt

# 1. Pretrain
python train_graphcl.py --data-path data/transactions.csv --save-path graphcl_model.pt

# 2. Train classifier
python detect.py --data-path data/transactions_labeled.csv --encoder-path graphcl_model.pt --save-path fraud_classifier.pt

# 3. Launch demo
streamlit run app.py
```
import argparse
import pandas as pd
import networkx as nx
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader
from torch_geometric.utils import from_networkx
from model_graphcl import GraphCLModel

class LabeledTransactionDataset(Dataset):
    """
    Builds a labeled PyG Data object per account:
      - node features: 1-D ones if none present
      - edge attribute 'amount' ignored by the model, but could be used
      - graph label in data.y
    """
    def __init__(
        self,
        csv_path: str,
        node_id_col: str = 'account_id',
        src_col: str = 'src',
        dst_col: str = 'dst',
        amount_col: str = 'amount',
        label_col: str = 'y'
    ):
        df = pd.read_csv(csv_path)
        self.graphs = []
        for acc in df[node_id_col].unique():
            sub = df[(df[src_col] == acc) | (df[dst_col] == acc)]
            G = nx.Graph()
            # add nodes
            ids = pd.concat([sub[src_col], sub[dst_col]]).unique()
            G.add_nodes_from(ids)
            # add edges
            for u, v, amt, lab in zip(sub[src_col], sub[dst_col],
                                      sub[amount_col], sub[label_col]):
                G.add_edge(u, v, amount=float(amt), y=int(lab))
            # convert to PyG Data
            data = from_networkx(G)
            # default 1-D node features if missing
            if data.x is None:
                data.x = torch.ones((data.num_nodes, 1), dtype=torch.float32)
            # graph label (assumes all edges in ego-graph share same label)
            first_label = sub[label_col].iloc[0]
            data.y = torch.tensor([int(first_label)], dtype=torch.long)
            self.graphs.append(data)

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx: int):
        return self.graphs[idx]

class FraudClassifier(nn.Module):
    def __init__(self, encoder: GraphCLModel, hidden_dim: int, num_classes: int = 2):
        super().__init__()
        # freeze encoder
        self.encoder = encoder
        for param in self.encoder.parameters():
            param.requires_grad = False
        # linear readout
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, edge_index, batch):
        # encoder returns projection head output, so we grab intermediate features:
        # replicate GraphCLModel's forward up to before proj_head
        # but simplest: call encoder.conv1 / conv2 / pool directly
        h = torch.relu(self.encoder.conv1(x, edge_index))
        h = torch.relu(self.encoder.conv2(h, edge_index))
        h = self.encoder.pool(h, batch)
        return self.classifier(h)

def train_classifier(args):
    # 1. Dataset & DataLoader
    ds     = LabeledTransactionDataset(args.data_path)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True)

    # 2. Device & Models
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # infer dims from first graph
    sample = ds[0]
    in_dim = sample.x.shape[1]

    # load pretrained GraphCL encoder
    graphcl = GraphCLModel(in_channels=in_dim,
                           hidden_dim=args.hidden_dim,
                           proj_dim=args.proj_dim)
    graphcl.load_state_dict(torch.load(args.encoder_path))
    graphcl.to(device)

    model = FraudClassifier(graphcl, args.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    # 3. Training loop
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        total_acc  = 0.0
        for data in loader:
            data = data.to(device)
            logits = model(data.x, data.edge_index, data.batch)
            loss   = criterion(logits, data.y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            total_acc  += (preds == data.y).float().mean().item()

        print(f"[Epoch {epoch:03d}] Loss: {total_loss/len(loader):.4f}  "
              f"Acc: {total_acc/len(loader):.4f}")

    # 4. Save classifier
    torch.save(model.state_dict(), args.save_path)
    print(f"Classifier saved to {args.save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Train downstream fraud classifier")
    parser.add_argument("--data-path",    required=True,
                        help="Path to transactions_labeled.csv")
    parser.add_argument("--encoder-path", required=True,
                        help="Path to pretrained graphcl_model.pt")
    parser.add_argument("--epochs",       type=int, default=20)
    parser.add_argument("--batch-size",   type=int, default=16)
    parser.add_argument("--lr",           type=float, default=1e-3)
    parser.add_argument("--hidden-dim",   type=int, default=128)
    parser.add_argument("--proj-dim",     type=int, default=64)
    parser.add_argument("--save-path",    default="fraud_classifier.pt")
    args = parser.parse_args()

    train_classifier(args)


import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv, global_mean_pool

class GraphCLModel(nn.Module):
    """
    Graph Contrastive Learning model: GCN encoder + projection head.
    """
    def __init__(self, in_channels: int, hidden_dim: int = 128, proj_dim: int = 64):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.pool = global_mean_pool
        self.proj_head = nn.Sequential(
            nn.Linear(hidden_dim, proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim)
        )

    def forward(self, x, edge_index, batch):
        h = torch.relu(self.conv1(x, edge_index))
        h = torch.relu(self.conv2(h, edge_index))
        h = self.pool(h, batch)
        return self.proj_head(h)

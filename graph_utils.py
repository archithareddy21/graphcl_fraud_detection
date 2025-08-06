import pandas as pd
import numpy as np
import networkx as nx
from torch.utils.data import Dataset
from torch_geometric.utils import from_networkx
import torch

class TransactionGraphDataset(Dataset):
    """
    Loads transaction CSV, builds ego‐graphs per account,
    applies augmentations, and returns two PyG Data objects.
    """
    def __init__(
        self,
        csv_path: str,
        node_id_col: str = 'account_id',
        src_col: str = 'src',
        dst_col: str = 'dst',
        amount_col: str = 'amount',
        augmentations: dict | None = None
    ):
        self.df = pd.read_csv(csv_path)
        self.node_id_col, self.src_col, self.dst_col = node_id_col, src_col, dst_col
        self.amount_col = amount_col
        self.augmentations = augmentations or {}
        self.graphs = self._build_ego_graphs()

    def _build_ego_graphs(self) -> list[nx.Graph]:
        graphs: list[nx.Graph] = []
        for acc in self.df[self.node_id_col].unique():
            sub = self.df[(self.df[self.src_col] == acc) | (self.df[self.dst_col] == acc)]
            G = nx.Graph()
            ids = pd.concat([sub[self.src_col], sub[self.dst_col]]).unique()
            G.add_nodes_from(ids)
            for u, v, amt in zip(sub[self.src_col], sub[self.dst_col], sub[self.amount_col]):
                G.add_edge(u, v, amount=float(amt))
            graphs.append(G)
        return graphs

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, idx: int):
        # 1) pick and augment two views
        g = self.graphs[idx]
        g1 = self.augment_graph(g)
        g2 = self.augment_graph(g)

        # 2) convert to PyG Data
        d1 = from_networkx(g1)
        d2 = from_networkx(g2)

        # 3) ensure features exist
        if d1.x is None:
            d1.x = torch.ones((d1.num_nodes, 1), dtype=torch.float32)
        if d2.x is None:
            d2.x = torch.ones((d2.num_nodes, 1), dtype=torch.float32)

        return d1, d2

    def augment_graph(self, g: nx.Graph) -> nx.Graph:
        G = g.copy()
        drop_prob = self.augmentations.get('drop_prob', 0.2)
        noise_std  = self.augmentations.get('noise_std', 0.01)

        # edge drop
        for edge in list(G.edges()):
            if np.random.rand() < drop_prob:
                G.remove_edge(*edge)

        # attribute noise
        for u, v, data in G.edges(data=True):
            data['amount'] *= 1 + np.random.normal(0, noise_std)

        return G

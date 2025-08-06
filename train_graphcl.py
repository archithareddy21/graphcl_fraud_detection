import argparse
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from model_graphcl import GraphCLModel
from graph_utils import TransactionGraphDataset

def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.5) -> torch.Tensor:
    z1, z2 = F.normalize(z1, dim=1), F.normalize(z2, dim=1)
    B = z1.size(0)
    reps = torch.cat([z1, z2], dim=0)           # 2B x D
    sim = (reps @ reps.T) / temperature         # 2B x 2B
    mask = ~torch.eye(2*B, device=sim.device, dtype=torch.bool)
    exp_sim = torch.exp(sim) * mask
    pos = torch.exp((z1 * z2).sum(dim=-1) / temperature)
    pos = torch.cat([pos, pos], dim=0)
    return -torch.log(pos / exp_sim.sum(dim=1)).mean()

def train_graphcl(args):
    # 1. Dataset & DataLoader
    ds     = TransactionGraphDataset(args.data_path,
                                     augmentations={'drop_prob': args.drop_prob,
                                                    'noise_std': args.noise_std})
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True)

    # 2. Device & Model dimension inference (take first batch)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sample1, _ = next(iter(loader))           # PyG Batch
    in_dim = sample1.x.shape[1]

    # 3. Build model + optimizer
    model = GraphCLModel(in_channels=in_dim,
                         hidden_dim=args.hidden_dim,
                         proj_dim=args.proj_dim).to(device)
    opt   = torch.optim.Adam(model.parameters(),
                             lr=args.lr,
                             weight_decay=args.weight_decay)

    # 4. Training loop
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        for batch1, batch2 in loader:
            batch1 = batch1.to(device)
            batch2 = batch2.to(device)

            z1 = model(batch1.x, batch1.edge_index, batch1.batch)
            z2 = model(batch2.x, batch2.edge_index, batch2.batch)
            loss = nt_xent_loss(z1, z2, temperature=args.temperature)

            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()

        print(f"Epoch {epoch:03d} | Loss: {total/len(loader):.4f}")

    # 5. Save encoder
    torch.save(model.state_dict(), args.save_path)
    print(f"Model saved to {args.save_path}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-path",   required=True)
    p.add_argument("--epochs",      type=int, default=100)
    p.add_argument("--batch-size",  type=int, default=32)
    p.add_argument("--lr",          type=float, default=1e-3)
    p.add_argument("--weight-decay",type=float, default=1e-5)
    p.add_argument("--drop-prob",   type=float, default=0.2)
    p.add_argument("--noise-std",   type=float, default=0.01)
    p.add_argument("--hidden-dim",  type=int, default=128)
    p.add_argument("--proj-dim",    type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--save-path",   default="graphcl_model.pt")
    args = p.parse_args()

    train_graphcl(args)

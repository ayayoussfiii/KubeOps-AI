import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv

from kubeops.topology import SERVICES


class RootCauseGNN(nn.Module):
    def __init__(self, in_dim=4, hidden=32):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden)
        self.conv2 = GCNConv(hidden, hidden)
        # service identity lets the head learn each node's position
        self.head = nn.Sequential(nn.Linear(hidden + in_dim + len(SERVICES), hidden),
                                  nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, data):
        h = F.relu(self.conv1(data.x, data.edge_index))
        h = F.relu(self.conv2(h, data.edge_index))
        ident = torch.eye(len(SERVICES)).repeat(data.x.size(0) // len(SERVICES), 1)
        return self.head(torch.cat([h, data.x, ident], 1)).view(-1, len(SERVICES))


def train(graphs, epochs=60, seed=0):
    torch.manual_seed(seed)
    model = RootCauseGNN()
    opt = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-4)
    for _ in range(epochs):
        for batch in DataLoader(graphs, batch_size=32, shuffle=True):
            opt.zero_grad()
            F.cross_entropy(model(batch), batch.y).backward()
            opt.step()
    return model.eval()


def probabilities(model, graphs):
    with torch.no_grad():
        return torch.cat([model(b).softmax(1) for b in DataLoader(graphs, batch_size=256)]).numpy()

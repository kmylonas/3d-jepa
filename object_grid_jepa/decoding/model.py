import torch
from torch import nn

from ..config import GridConfig
from ..model import point_ids


def query_inputs(queries, grid):
    ids = point_ids(queries, grid)
    ijk = torch.stack([ids // grid.size**2, (ids // grid.size) % grid.size, ids % grid.size], -1)
    centers = grid.lower + (ijk.to(queries.dtype) + .5) * grid.width
    offsets = (queries - centers) / grid.width
    normalized_centers = 2 * (centers - grid.lower) / (grid.upper - grid.lower) - 1
    return ids, torch.cat([offsets, normalized_centers], -1)


class LocalOccupancyDecoder(nn.Module):
    """One cell's feature plus its query position; no neighboring/global features."""
    def __init__(self, grid=GridConfig(), feature_width=96, hidden=128, depth=3):
        super().__init__()
        self.grid = grid
        self.feature_width = feature_width
        layers = []
        width = feature_width + 6
        for _ in range(depth):
            layers.extend([nn.Linear(width, hidden), nn.ReLU()])
            width = hidden
        layers.append(nn.Linear(width, 1))
        self.network = nn.Sequential(*layers)

    def logits_from_local(self, local_features, queries):
        _, position = query_inputs(queries, self.grid)
        return self.network(torch.cat([local_features, position], -1)).squeeze(-1)

    def forward(self, cell_features, queries):
        if cell_features.shape != (self.grid.cells, self.feature_width):
            raise ValueError('Expected exactly one feature per fixed grid cell')
        ids, _ = query_inputs(queries, self.grid)
        return self.logits_from_local(cell_features[ids], queries)


@torch.no_grad()
def decode_field(decoder, cell_features, queries, chunk=8192):
    if chunk < 1:
        raise ValueError('Query chunk must be positive')
    device = next(decoder.parameters()).device
    features = torch.as_tensor(cell_features, dtype=torch.float32, device=device)
    output = []
    for start in range(0, len(queries), chunk):
        xyz = torch.as_tensor(queries[start:start + chunk], dtype=torch.float32, device=device)
        output.append(decoder(features, xyz).sigmoid().cpu())
    return torch.cat(output).numpy()

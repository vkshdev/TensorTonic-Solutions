import torch

def bottleneck_block(x: torch.Tensor, W1: torch.Tensor, W2: torch.Tensor, W3: torch.Tensor, Ws: torch.Tensor | None) -> torch.Tensor:
    """
    Returns the bottleneck residual-block output with shape (batch, out_channels) and the dtype of x.
    """
    out = torch.relu(x @ W1)
    out = torch.relu(out @ W2)
    return torch.relu(out @ W3 + (x if Ws is None else x @ Ws))
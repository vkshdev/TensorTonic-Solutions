import torch

def conv_block(x: torch.Tensor, W1: torch.Tensor, W2: torch.Tensor, Ws: torch.Tensor) -> torch.Tensor:
    """
    Returns the projection residual-block output with shape (batch, out_channels) and the dtype of x.
    """
    hidden = torch.relu(x @ W1)
    return torch.relu(hidden @ W2 + x @ Ws)

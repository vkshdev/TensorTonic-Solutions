import torch

def identity_block(x: torch.Tensor, W1: torch.Tensor, W2: torch.Tensor) -> torch.Tensor:
    """
    Returns the identity residual-block output with the shape and dtype of x.
    """
    hidden = torch.relu(x @ W1.T)
    return torch.relu(hidden @ W2.T + x)
import torch

def forget_gate(h_prev: torch.Tensor, x_t: torch.Tensor,
                W_f: torch.Tensor, b_f: torch.Tensor) -> torch.Tensor:
    """
    Returns the forget-gate values with the shape and dtype of h_prev.
    """
    combined = torch.cat([h_prev, x_t], dim=-1)
    return torch.sigmoid(combined @ W_f.T + b_f)
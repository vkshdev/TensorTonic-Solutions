import torch

def bert_pooler(hidden_states: torch.Tensor, W_pool: torch.Tensor,
                b_pool: torch.Tensor) -> torch.Tensor:
    """
    Returns the pooled states with shape (B, D) and the dtype of hidden_states.
    """
    cls = hidden_states[:, 0, :]
    return torch.tanh(cls @ W_pool + b_pool)

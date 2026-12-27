import torch

def vanilla_rnn(X: torch.Tensor, h_0: torch.Tensor, W_xh: torch.Tensor,
                W_hh: torch.Tensor, W_hy: torch.Tensor, b_h: torch.Tensor,
                b_y: torch.Tensor) -> dict:
    """
    Returns a dictionary with outputs of shape (N, T, O) and final_hidden_state of shape (N, H), both with the dtype of X.
    """
    hidden = h_0
    outputs = []
    for x_t in X.unbind(dim=1):
        hidden = torch.tanh(x_t @ W_xh.T + hidden @ W_hh.T + b_h)
        outputs.append(hidden @ W_hy.T + b_y)
    return {"outputs": torch.stack(outputs, dim=1), "final_hidden_state": hidden}

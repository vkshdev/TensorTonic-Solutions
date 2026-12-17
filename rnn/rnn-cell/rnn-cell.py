import torch

def rnn_cell(x_t: torch.Tensor, h_prev: torch.Tensor, W_xh: torch.Tensor,
             W_hh: torch.Tensor, b_h: torch.Tensor) -> torch.Tensor:
    """
    Returns the next hidden state with the shape of h_prev and the dtype of x_t.
    """
    input_part = x_t @ W_xh.T
    hidden_part = h_prev @ W_hh.T
    h_t = torch.tanh(input_part + hidden_part + b_h)
    return h_t
import torch

def lstm_forward(X: torch.Tensor, W_f: torch.Tensor, W_i: torch.Tensor,
                 W_c: torch.Tensor, W_o: torch.Tensor, b_f: torch.Tensor,
                 b_i: torch.Tensor, b_c: torch.Tensor, b_o: torch.Tensor,
                 W_y: torch.Tensor, b_y: torch.Tensor) -> dict:
    """
    Returns a dictionary with outputs of shape (N, T, O), final_hidden_state of shape (N, H) and final_cell_state of shape (N, H), all with the dtype of X.
    """
    
    N, T, _ = X.shape
    H = b_f.shape[0]
    hidden = torch.zeros(N, H,
        dtype=X.dtype,
        device=X.device)
    cell = torch.zeros_like(hidden)
    outputs = []

    for t in range(T):
        x_t = X[:, t, :]
        joined = torch.cat((hidden, x_t), dim=-1)
        f_t = torch.sigmoid(joined @ W_f.T + b_f)
        i_t = torch.sigmoid(joined @ W_i.T + b_i)
        c_tilde = torch.tanh(joined @ W_c.T + b_c)
        cell = f_t * cell + i_t * c_tilde
        o_t = torch.sigmoid(joined @ W_o.T + b_o)
        hidden = o_t * torch.tanh(cell)
        outputs.append(hidden @ W_y.T + b_y)
    outputs = torch.stack(outputs, dim=1)

    return {"outputs": outputs,
        "final_hidden_state": hidden,
        "final_cell_state": cell,}
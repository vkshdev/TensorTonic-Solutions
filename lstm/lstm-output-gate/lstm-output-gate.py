import torch
def output_gate(h_prev: torch.Tensor, x_t: torch.Tensor, C_t: torch.Tensor,
                W_o: torch.Tensor, b_o: torch.Tensor) -> dict:
    """
    Returns a dictionary with output_gate and hidden_state, both with the shape and dtype of h_prev.
    """
    joined = torch.cat((h_prev, x_t), dim=-1)
    output_gate = torch.sigmoid(
        joined @ W_o.T + b_o)
    hidden_state = output_gate * torch.tanh(C_t)
    return {"output_gate": output_gate, "hidden_state": hidden_state,}
import torch

def sgns_sgd_step(W_in: torch.Tensor, W_out: torch.Tensor,
                  center_id: int, pos_id: int,
                  neg_ids: torch.Tensor, lr: float) -> dict:
    """
    Returns updated W_in and W_out float64 tensors in a dictionary.
    """
    
    v = W_in[center_id]
    u = W_out[pos_id]
    neg = W_out[neg_ids]
    pos_grad = torch.sigmoid(u @ v) - 1
    neg_grad = torch.sigmoid(neg @ v)
    grad_v = pos_grad * u + neg_grad @ neg
    grad_out = neg_grad[:, None] * v
    grad_out = torch.cat((pos_grad * v.unsqueeze(0), grad_out))
    ids = torch.cat((neg_ids.new_tensor([pos_id]), neg_ids))
    new_in = W_in.clone()
    new_out = W_out.clone()
    new_in[center_id] -= lr * grad_v
    new_out.index_add_(0, ids, -lr * grad_out)
    return {"W_in": new_in, "W_out": new_out}
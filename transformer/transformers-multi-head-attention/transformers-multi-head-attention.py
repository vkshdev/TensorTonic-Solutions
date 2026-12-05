import torch

def multi_head_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                         W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor,
                         W_o: torch.Tensor, num_heads: int) -> torch.Tensor:
    """
    Returns the multi-head attention output with shape (batch, query_length, d_model) and the dtype of Q.
    """
    batch_size, seq_length, d_model = Q.shape
    d_k = d_model // num_heads
    q = Q @ W_q
    k = K @ W_k
    v = V @ W_v
    q = q.reshape(batch_size, seq_length, num_heads, d_k).transpose(1, 2)
    k = k.reshape(batch_size, seq_length, num_heads, d_k).transpose(1, 2)
    v = v.reshape(batch_size, seq_length, num_heads, d_k).transpose(1, 2)

    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    weights = torch.softmax(scores, dim=-1)
    heads = torch.matmul(weights, v)
    heads = heads.transpose(1, 2).reshape(batch_size, seq_length, d_model)
    return heads @ W_o
import torch

def judge_length_debiasing(
    num_models: int, model_a: torch.Tensor, model_b: torch.Tensor,
    length_differences: torch.Tensor, outcomes: torch.Tensor,
    steps: int, learning_rate: int | float,
) -> dict:
    """
    Returns a dict: length_coefficient (float), debiased_probabilities and model_win_rates (float64 tensors).
    """
    
    device = outcomes.device
    utilities = torch.zeros(
        num_models,
        dtype=torch.float64,
        device=device)
    beta = torch.tensor(
        0.0,
        dtype=torch.float64,
        device=device)

    m = len(outcomes)
    if m > 0:
        for _ in range(steps):
            logits = (
                utilities[model_a]
                - utilities[model_b]
                + beta * length_differences)
            probs = torch.sigmoid(logits)
            error = probs - outcomes

            grad_u = torch.zeros_like(utilities)
            grad_u.index_add_(0, model_a, error)
            grad_u.index_add_(0, model_b, -error)
            grad_u /= m
            grad_beta = torch.mean(error * length_differences)
            utilities.sub_(learning_rate * grad_u)
            beta.sub_(learning_rate * grad_beta)
            utilities.sub_(utilities.mean())

        debiased_probabilities = torch.sigmoid(
            utilities[model_a] - utilities[model_b])
    else:
        debiased_probabilities = torch.empty(
            0,
            dtype=torch.float64,
            device=device)
    win_sum = torch.zeros(
        num_models,
        dtype=torch.float64,
        device=device)
    counts = torch.zeros(
        num_models,
        dtype=torch.float64,
        device=device)

    if m > 0:
        win_sum.index_add_(0, model_a, debiased_probabilities)
        win_sum.index_add_(0, model_b, 1.0 - debiased_probabilities)
        counts.index_add_(
            0,
            model_a,
            torch.ones_like(debiased_probabilities))
        counts.index_add_(
            0,
            model_b,
            torch.ones_like(debiased_probabilities))
    model_win_rates = torch.full(
        (num_models,),
        0.5,
        dtype=torch.float64,
        device=device)
    seen = counts > 0
    model_win_rates[seen] = win_sum[seen] / counts[seen]
    return {
        "length_coefficient": float(beta),
        "debiased_probabilities": debiased_probabilities,
        "model_win_rates": model_win_rates,}
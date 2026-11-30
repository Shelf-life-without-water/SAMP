import torch
import torch.distributed as dist
from torch.nn import functional as F


def distributed():
    return dist.is_available() and dist.is_initialized()


def world_size():
    return dist.get_world_size() if distributed() else 1


def rank():
    return dist.get_rank() if distributed() else 0


class FullGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        if world_size() == 1:
            return x
        values = [torch.empty_like(x) for _ in range(world_size())]
        dist.all_gather(values, x.contiguous())
        return torch.cat(values, 0)

    @staticmethod
    def backward(ctx, grad):
        if world_size() == 1:
            return grad

        grad = grad.contiguous().clone()
        dist.all_reduce(grad)
        return grad.chunk(world_size(), dim=0)[rank()].contiguous()


def gather(x):
    return FullGather.apply(x)


def gather_no_grad(x):
    if world_size() == 1:
        return x
    values = [torch.empty_like(x) for _ in range(world_size())]
    dist.all_gather(values, x.contiguous())
    return torch.cat(values, 0)


def spectral_penalty(features):

    f = gather(F.normalize(features.float(), dim=-1, eps=1e-8))
    f = f - f.mean(0, keepdim=True)
    gram = f @ f.T
    trace = gram.diagonal().sum()
    if not torch.isfinite(trace.detach()).item() or trace.detach().item() <= 1e-8:
        raise RuntimeError(
            "Spectral penalty: collapsed/nonfinite centered features (trace <= 1e-8)"
        )
    maximum_rank = min(len(f) - 1, f.shape[1])
    if maximum_rank < 1:
        raise ValueError("Spectral penalty requires at least two global examples")
    concentration = gram.square().sum() / trace.square()
    penalty = maximum_rank * concentration - 1.0
    return penalty, {
        "spectrum_effective_rank": 1.0 / concentration.detach(),
        "spectrum_trace": trace.detach(),
        "spectrum_rank_bound": features.new_tensor(float(maximum_rank)),
    }


def physical_indices(batch, branch, grid, device):

    t, f = grid
    if branch == "time":
        rows = torch.rand(batch, t, device=device).argsort(1)[:, : max(1, int(t * 0.4))]
        return (rows[..., None] * f + torch.arange(f, device=device)).flatten(1)
    bands = torch.rand(batch, f, device=device).argsort(1)[:, : max(1, f // 2)]
    return (torch.arange(t, device=device)[None, :, None] * f + bands[:, None]).flatten(
        1
    )


def visibility_partition(time_ids, frequency_ids, num_patches):

    time_set, frequency_set = set(time_ids), set(frequency_ids)
    universe = set(range(num_patches))
    if len(time_set) != len(time_ids) or len(frequency_set) != len(frequency_ids):
        raise ValueError("Duplicate context coordinate")
    if not time_set <= universe or not frequency_set <= universe:
        raise ValueError("Context coordinate outside the physical grid")
    return {
        "common": time_set & frequency_set,
        "time_only": time_set - frequency_set,
        "frequency_only": frequency_set - time_set,
        "neither": universe - time_set - frequency_set,
    }


def shared_physical_indices(batch_size, grid, device):

    t, f = map(int, grid)
    if batch_size < 1 or t < 2 or f < 2:
        raise ValueError("Need a nonempty batch and at least a 2x2 physical grid")
    lengths = (max(1, int(t * 0.4)) * f, t * max(1, f // 2))
    if not distributed() or dist.get_rank() == 0:
        time_ids = physical_indices(1, "time", (t, f), device)
        freq_ids = physical_indices(1, "freq", (t, f), device)
    else:
        time_ids = torch.empty(1, lengths[0], device=device, dtype=torch.long)
        freq_ids = torch.empty(1, lengths[1], device=device, dtype=torch.long)
    if distributed():
        dist.broadcast(time_ids, 0)
        dist.broadcast(freq_ids, 0)
    return time_ids.expand(batch_size, -1), freq_ids.expand(batch_size, -1)


def route_masks(time_ids, freq_ids, valid):

    a = torch.zeros_like(valid)
    b = torch.zeros_like(valid)
    a.scatter_(1, time_ids, True)
    b.scatter_(1, freq_ids, True)
    return {
        "common": a & b & valid,
        "from_time": ~a & b & valid,
        "from_frequency": a & ~b & valid,
        "neither": ~a & ~b & valid,
        "missing_time": ~a & valid,
        "missing_frequency": ~b & valid,
        "time_visible": a & valid,
        "frequency_visible": b & valid,
    }


def valid_l1(prediction, target, selected):

    if prediction.shape != target.shape or selected.shape != prediction.shape[:2]:
        raise ValueError("Prediction/teacher/route shape mismatch")
    if selected.dtype != torch.bool:
        raise ValueError("Prediction route must be boolean")
    p, y = prediction[selected].float(), target.detach()[selected].float()
    count = selected.sum().to(dtype=torch.float64) * prediction.shape[-1]
    bad = (~torch.isfinite(p).all() | ~torch.isfinite(y).all()).to(torch.int32)
    if distributed():
        dist.all_reduce(count)
        dist.all_reduce(bad, op=dist.ReduceOp.MAX)
    if bool(bad):
        raise FloatingPointError("Nonfinite selected prediction/teacher target")

    numerator = (p - y).abs().sum()
    loss = numerator * world_size() / count.clamp_min(1).to(numerator.dtype)
    return loss, count.detach() / prediction.shape[-1]


def eligible_contrast(z_time, z_frequency, eligible, temperature=0.1):

    a = gather(F.normalize(z_time.float(), dim=-1))
    b = gather(F.normalize(z_frequency.float(), dim=-1))
    keep = gather_no_grad(eligible.bool())
    a, b = a[keep], b[keep]
    n = len(a)
    if n < 2:
        zero = (a.sum() + b.sum()) * 0.0
        return zero, zero.detach(), zero.detach().new_tensor(float(n))
    eye = torch.eye(n, device=a.device, dtype=torch.bool)
    aa = (a @ a.T / temperature)[~eye].reshape(n, n - 1)
    bb = (b @ b.T / temperature)[~eye].reshape(n, n - 1)
    ab, ba = a @ b.T / temperature, b @ a.T / temperature
    logits = torch.cat((torch.cat((ab, aa), 1), torch.cat((ba, bb), 1)), 0)
    labels = torch.arange(n, device=a.device).repeat(2)
    loss = F.cross_entropy(logits, labels)
    accuracy = (logits.argmax(-1) == labels).float().mean()
    return loss, accuracy, loss.detach().new_tensor(float(n))

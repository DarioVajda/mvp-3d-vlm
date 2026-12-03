"""AlignedXAttn on a long video (more than QUERY_CHUNK visual tokens) attends row block by row block, recomputing each
block in the backward pass: outputs and gradients (inputs, q/k/v/o weights, the 3D bias slopes nu) match the one-block
attention, in fp32 and in bf16 (to bf16 rounding), and the peak memory of a 9B-sized step (32 heads, D 4096, 27,648
visual tokens, the size that ran out of memory) is printed for both.

  slurm/submit.sh -J check_chunk -t 00:20:00 -- python -m mvp.fusion.checks.chunk
"""
import torch

from mvp.fusion.modules import AlignedXAttn
from mvp.fusion.points import ScenePoints


def setup(N, D, H, dtype, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    m = AlignedXAttn(D, H, pe="3d", nu=1.5).cuda().to(dtype)
    with torch.no_grad():
        for p in m.parameters():  # o is zero at init, which would hide errors in everything before it
            p.copy_(torch.randn(p.shape, generator=g, device="cuda", dtype=torch.float).to(dtype) * 0.05 + (1.5 if p.ndim == 1 and p.shape[0] == H else 0))
    T = 32
    pos = torch.stack([torch.arange(N, device="cuda") // (N // T), torch.zeros(N, device="cuda", dtype=torch.long),
                       torch.arange(N, device="cuda") % (N // T)], 1)
    xyz = torch.randn(N, 3, generator=g, device="cuda") * 5
    pts = ScenePoints(xyz=xyz, low=torch.zeros(N, dtype=torch.bool, device="cuda"),
                      dist=torch.cdist(xyz, xyz).clamp_max(8.0), scale=1.0)
    y = torch.randn(2, N, D, generator=g, device="cuda").to(dtype).requires_grad_()
    geo = torch.randn(N, D, generator=g, device="cuda").to(dtype).requires_grad_()
    return m, y, geo, pos, pts


def run(m, y, geo, pos, pts, chunk):
    m.QUERY_CHUNK = chunk
    for p in [y, geo, *m.parameters()]:
        p.grad = None
    out = m(y, geo, pos, pts)
    (out.float() * torch.linspace(-1, 1, out.shape[-1], device="cuda")).sum().backward()
    return out.detach().float(), {n: p.grad.float().clone() for n, p in [("y", y), ("geo", geo), *m.named_parameters()]}


def main():
    for dtype, tol in ((torch.float32, 1e-4), (torch.bfloat16, 3e-2)):
        m, y, geo, pos, pts = setup(10_000, 512, 4, dtype)
        ref, gref = run(m, y, geo, pos, pts, 10 ** 9)  # one block
        out, gout = run(m, y, geo, pos, pts, 4096)     # three blocks
        rel = lambda a, b: ((a - b).norm() / b.norm().clamp_min(1e-12)).item()
        errs = {"out": rel(out, ref), **{n: rel(gout[n], gref[n]) for n in gref}}
        print(dtype, " ".join(f"{k} {v:.1e}" for k, v in errs.items()), flush=True)
        assert all(v < tol for v in errs.values()), errs
    m, y, geo, pos, pts = setup(27_648, 4096, 32, torch.bfloat16)
    y = y[:1].detach().requires_grad_()
    for chunk in (4096, 10 ** 9):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        try:
            run(m, y, geo, pos, pts, chunk)
            print(f"9B-sized step, {'one block' if chunk > 27_648 else f'blocks of {chunk}'}: peak "
                  f"{(torch.cuda.max_memory_allocated() - base) / 2 ** 30:.1f} GiB above the inputs", flush=True)
        except torch.OutOfMemoryError:
            print("9B-sized step, one block: out of memory", flush=True)
    print("ok")


if __name__ == "__main__":
    main()

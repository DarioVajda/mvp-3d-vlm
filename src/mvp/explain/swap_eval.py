"""Attention-swap ablation of a trained AlignedXAttn arm."""
import argparse, sys, types
sys.path.insert(0, "src")
import torch

from mvp.fusion.modules import AlignedXAttn


def _finish(self, out, B, N, D):
    return self.o(out.transpose(1, 2).reshape(B, N, D))


def forward_bias(self, y, g, pos, pts=None, kv=None):
    B, N, D = y.shape
    _, _, v = self.project(y, g, pos, pts, kv)
    outs = []
    for i in range(0, N, self.QUERY_CHUNK):
        a = self.bias(pos, torch.float, pts, slice(i, i + self.QUERY_CHUNK))[0].softmax(-1)  # [H, n, N]
        outs.append(torch.einsum("hnm,bhmd->bhnd", a.to(v.dtype), v))
    return _finish(self, torch.cat(outs, 2), B, N, D)


def forward_uniform(self, y, g, pos, pts=None, kv=None):
    B, N, D = y.shape
    _, _, v = self.project(y, g, pos, pts, kv)
    return _finish(self, v.mean(2, keepdim=True).expand(-1, -1, N, -1), B, N, D)


def forward_diag(self, y, g, pos, pts=None, kv=None):
    B, N, D = y.shape
    _, _, v = self.project(y, g, pos, pts, kv)
    return _finish(self, v, B, N, D)


MODES = {"learned": None, "bias": forward_bias, "uniform": forward_uniform, "diag": forward_diag}


def patch(model, mode):
    fwd = MODES[mode]
    n = 0
    for m in model.modules():
        if isinstance(m, AlignedXAttn):
            n += 1
            if fwd is not None:
                m.forward = types.MethodType(fwd, m)
    assert n > 0, "no AlignedXAttn in this model (not an aligned cross-attention arm)"
    print(f"swap_eval: mode={mode}, patched {n} AlignedXAttn blocks", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int, default=5750)
    ap.add_argument("--mode", choices=list(MODES), required=True)
    ap.add_argument("--ids", required=True, help="file with one question id per line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--nframes", type=int, default=32)
    args = ap.parse_args()
    ckpt = f"experiments/results/train/{args.run}/branches/step{args.step}/final.pt"

    from mvp.fusion import model as M
    orig = M.FusionVL.load
    M.FusionVL.load = staticmethod(lambda path, **kw: patch(orig(path, **kw), args.mode))

    from mvp.eval import vsibench as EV
    sys.argv = ["vsibench", "--fusion-ckpt", ckpt, "--nframes", str(args.nframes), "--split", "full",
                "--ids", args.ids, "--out", args.out]
    EV.main()


if __name__ == "__main__":
    main()

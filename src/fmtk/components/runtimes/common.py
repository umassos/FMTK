"""Pieces shared by the runtimes in this package.

Precision names, the same in every runtime and benchmark:
    fp32  full FP32 everywhere, no TF32
    tf32  FP32 storage, matrix multiplies (and convolutions) in TF32
    fp16  mixed precision: matrix multiplies in FP16, sensitive ops kept in FP32
    bf16  as fp16, with BF16
"""
import gc
import hashlib
from contextlib import contextmanager, nullcontext

import torch

PRECISIONS = ("fp32", "tf32", "fp16", "bf16")
LOW_DTYPE = {"fp32": torch.float32, "tf32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def check_precision(precision, supported=PRECISIONS):
    if precision not in supported:
        raise ValueError(f"precision must be one of {list(supported)}, got {precision!r}")


@contextmanager
def precision_context(precision, device_type="cuda"):
    """Run (eager or torch.compile'd) PyTorch code at `precision`."""
    check_precision(precision)
    prev = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    tf32 = precision == "tf32"
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    try:
        if precision in ("fp16", "bf16"):
            with torch.autocast(device_type, dtype=LOW_DTYPE[precision]):
                yield
        else:
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev


def pad_rows(t, n):
    """Pad dim 0 up to n rows by repeating the last row, so padded rows are valid inputs."""
    k = t.shape[0]
    if k == n:
        return t
    return torch.cat([t, t[-1:].expand(n - k, *t.shape[1:])], dim=0)


def cast_floats(args, dtype):
    """Cast floating tensors to `dtype`, and make every tensor contiguous: engines
    (TensorRT, ONNX Runtime) need that, and views like x[:, 0, :] are not."""
    return [(a.to(dtype) if a.is_floating_point() else a).contiguous() for a in args]


class FixedBatch:
    """Calls `engine` with exactly `rows` rows: a smaller batch is padded by
    repeating its last row, a larger one is split into chunks, and the padding
    is trimmed off the output. Returned by every runtime's compile()."""

    def __init__(self, engine, rows, input_dtype=torch.float32, context=None):
        self.engine = engine
        self.rows = rows
        self.input_dtype = input_dtype   # dtype of the engine's floating inputs
        self.context = context           # e.g. a precision context, entered around each call

    @torch.no_grad()
    def __call__(self, *args):
        n = args[0].shape[0]
        outs = []
        with (self.context() if self.context else nullcontext()):
            for s in range(0, n, self.rows):
                chunk = [a[s: s + self.rows] for a in args]
                k = chunk[0].shape[0]
                chunk = cast_floats([pad_rows(a, self.rows) for a in chunk], self.input_dtype)
                outs.append(self.engine(*chunk)[:k])
        out = torch.cat(outs, dim=0)
        # Same dtype as PyTorch would return, so decoders see no difference.
        if out.is_floating_point() and args[0].is_floating_point():
            out = out.to(args[0].dtype)
        return out


def cache_key(core, args, device, precision, options):
    """File name stem for a built engine or exported model. Covers the module's
    structure (its repr, which includes e.g. DINOv2's `layers`), a fingerprint of
    its weights (catches e.g. a merged LoRA), the input shapes, every build
    option, and the GPU."""
    weight_sums = torch.stack([p.detach().double().sum() for p in core.parameters()])
    opts = repr(sorted((k, sorted(map(str, v)) if isinstance(v, (set, list, tuple)) else str(v))
                       for k, v in options.items()))
    h = hashlib.sha1()
    for part in (repr(core).encode(), weight_sums.cpu().numpy().tobytes(), opts.encode()):
        h.update(part)
    shapes = "_".join("x".join(map(str, a.shape)) for a in args)
    gpu = torch.cuda.get_device_name(device).replace(" ", "") if device.type == "cuda" else "cpu"
    return f"{type(core).__name__.lstrip('_')}-{precision}-{h.hexdigest()[:10]}-{shapes}-{gpu}"


def offload(module):
    """Move a module's weights to CPU and hand the freed GPU memory back."""
    module.to("cpu")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

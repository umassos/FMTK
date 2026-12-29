"""torch.compile runtime for FMTK backbones (inference only, experimental).

PyTorch's own compiler (TorchInductor): it fuses operations and, in the
max-autotune modes, benchmarks generated kernels against cuBLAS for each
matrix multiply. Nothing to install beyond PyTorch.

    backbone.use_runtime(TorchCompileRuntime(precision="fp16", batch_size=32))

torch.compile does not change precision by itself, so this runtime applies it:
TF32 flags for "fp32"/"tf32", autocast for "fp16"/"bf16" (runtimes/common.py).

Weights (fp16/bf16 only):
    weights="fp32" : the backbone's own FP32 weights, run under autocast (no copy,
                     nothing offloaded)
    weights="cast" : a copy of the network cast to the precision and compiled
                     without autocast; the FP32 original moves to CPU. Stores
                     weights the way TensorRT and ONNX Runtime do.

Inputs are padded or chunked to a fixed batch, like the other runtimes, so the
compiled graph never sees a new shape and never recompiles.

Compiled code is not cached between processes here; Inductor's own caches
(under /tmp/torchinductor_<user>) make later compiles faster.
"""
import copy
import time
from contextlib import nullcontext

import torch

from fmtk.components.runtimes.common import (LOW_DTYPE, FixedBatch, cast_floats, check_precision, offload,
                                             pad_rows, precision_context)


class TorchCompileRuntime:
    def __init__(self, precision="fp32", batch_size=None, mode="max-autotune-no-cudagraphs",
                 weights="fp32", logger=None, **compile_kwargs):
        """
        precision      : "fp32", "tf32", "fp16" or "bf16" (see runtimes/common.py)
        batch_size     : rows per call (for DINOv2, images). None: the first batch's size.
        mode           : torch.compile mode. The default autotunes kernels like TensorRT
                         does, without CUDA graphs (TensorRT here doesn't use them either).
                         "default" compiles much faster.
        weights        : "fp32" (autocast) or "cast" (a copy cast to the precision; fp16/bf16 only).
                         See the module docstring.
        logger         : fmtk Logger; the compile is recorded as section "compile_build"
        compile_kwargs : passed to torch.compile
        """
        check_precision(precision)
        if weights not in ("fp32", "cast"):
            raise ValueError(f"weights must be 'fp32' or 'cast', not {weights!r}")
        if weights == "cast" and precision not in LOW_DTYPE:
            raise ValueError(f"weights='cast' needs precision fp16 or bf16, not {precision!r}")
        self.precision = precision
        self.batch_size = batch_size
        self.mode = mode
        self.weights = weights
        self.logger = logger
        self.compile_kwargs = compile_kwargs

        # Filled in by compile(), for reporting
        self.build_time_s = None
        self.loaded_from_cache = False
        self.segments = None     # {"graphs": n}: more than 1 means graph breaks

    @torch.no_grad()
    def compile(self, core, example_args):
        from torch._dynamo.utils import counters

        device = example_args[0].device
        rows = self.batch_size or example_args[0].shape[0]
        # Contiguous, as FixedBatch passes them later: a different memory layout would recompile
        args = [pad_rows(a[:rows], rows).contiguous() for a in example_args]

        if self.weights == "cast":
            dtype = LOW_DTYPE[self.precision]
            # Cast a CPU copy, then move it: cast on the GPU, the new weights share blocks
            # with the freed FP32 copy, which the allocator then cannot release.
            if device.type == "cuda":
                offload(core)
            core = copy.deepcopy(core).to(dtype).to(device)
            args = cast_floats(args, dtype)
            input_dtype, context = dtype, nullcontext     # weights already at the precision: no autocast
        else:
            input_dtype = torch.float32

            def context():
                return precision_context(self.precision, device.type)

        compiled = torch.compile(core.eval(), mode=self.mode, dynamic=False, **self.compile_kwargs)
        graphs_before = counters["stats"]["unique_graphs"]
        ctx = self.logger.measure("compile_build", device=device) if self.logger else nullcontext()
        print(f"[torch.compile] Compiling {type(core).__name__.lstrip('_')}: precision {self.precision}, "
              f"weights {self.weights}, mode {self.mode}, {rows} rows per call.")
        t0 = time.perf_counter()
        with ctx, context():
            compiled(*args)               # compile now, not on the first real batch
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        self.build_time_s = time.perf_counter() - t0
        self.segments = {"graphs": counters["stats"]["unique_graphs"] - graphs_before}
        return FixedBatch(compiled, rows, input_dtype=input_dtype, context=context)

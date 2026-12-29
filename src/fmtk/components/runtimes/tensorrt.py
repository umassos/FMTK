"""TensorRT runtime for FMTK backbones (inference only, experimental).

A runtime replaces only the backbone's core network. Preprocessing, predict(),
decoders and Pipeline stay as they are:

    from fmtk.components.backbones.dinov2 import DinoV2Model
    from fmtk.components.runtimes.tensorrt import TensorRTRuntime

    backbone = DinoV2Model("cuda", "base")
    backbone.use_runtime(TensorRTRuntime(precision="fp16", batch_size=32, cache_dir="engines/"))
    P = Pipeline(backbone)        # the engine is built (or loaded) on the first batch
    ...
    backbone.use_runtime(None)    # back to PyTorch

Precision names are those of runtimes/common.py. Note that "fp32" here really
is FP32: TensorRT on its own would use TF32 for FP32 layers, so this runtime
turns that off unless you ask for "tf32".

The engine is built for a fixed number of rows (batch_size). A smaller batch
is padded by repeating its last row; a larger one is split into chunks.

Not supported: training (TensorRT has no backward pass) and LoRA adapters.
Merge a trained LoRA into the weights first (peft's merge_and_unload()).

compile=False skips TensorRT and runs the prepared module (a copy, cast when
weights="cast") in PyTorch with the same padding and chunking. It needs no
TensorRT, so it can check those on any machine.
"""
import copy
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from fmtk.components.runtimes.common import (
    LOW_DTYPE, FixedBatch, cache_key, cast_floats, check_precision, offload, pad_rows)


class TensorRTRuntime:
    def __init__(self, precision="fp16", batch_size=None, weights="fp32", cache_dir=None,
                 offload_pytorch=True, compile=True, logger=None, **compile_kwargs):
        """
        precision       : "fp32", "tf32", "fp16" or "bf16" (see runtimes/common.py).
                          With fp16/bf16, layers TensorRT keeps in FP32 may use TF32.
        batch_size      : rows per engine call (for DINOv2, images). None: the size
                          of the first batch.
        weights         : "fp32" keeps FP32 weights and inputs and lets TensorRT pick
                          lower-precision kernels where it chooses (mixed precision).
                          "cast" casts the whole network and its inputs to `precision`
                          first, so every layer (LayerNorm, softmax too) runs in it.
        cache_dir       : where to save and load built engines (see common.cache_key)
        offload_pytorch : after building, move the backbone's PyTorch weights to CPU so
                          GPU memory holds only the engine. use_runtime(None) moves them
                          back. Ignored when compile=False.
        compile         : False runs the prepared module in PyTorch (no TensorRT needed)
        logger          : fmtk Logger; the build is recorded as section "trt_build"
        compile_kwargs  : passed to torch_tensorrt.compile, e.g. torch_executed_ops={...}
        """
        check_precision(precision)
        if weights not in ("fp32", "cast"):
            raise ValueError(f"weights must be 'fp32' or 'cast', got {weights!r}")
        self.precision = precision
        self.dtype = LOW_DTYPE[precision]
        self.weights = weights
        # dtype of the module's weights and of the engine's floating inputs
        self.weight_dtype = self.dtype if weights == "cast" else torch.float32
        self.batch_size = batch_size
        self.use_tensorrt = compile
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.offload_pytorch = offload_pytorch and compile
        self.logger = logger
        self.compile_kwargs = compile_kwargs

        # Filled in by compile(), for reporting
        self.build_time_s = None
        self.loaded_from_cache = False
        self.segments = None     # {"tensorrt": n, "pytorch": n} graph pieces after partitioning

    def _build_options(self):
        """Everything torch_tensorrt.compile gets besides the module and inputs."""
        if self.weights == "cast" or self.dtype == torch.float32:
            precisions = {self.dtype}
        else:
            precisions = {torch.float32, self.dtype}
        opts = {"enabled_precisions": precisions}
        if self.precision == "fp32":
            opts["disable_tf32"] = True      # TensorRT uses TF32 for FP32 layers by default
        opts.update(self.compile_kwargs)
        return opts

    @torch.no_grad()
    def compile(self, core, example_args):
        """Build (or load) an engine for `core` from one batch of its inputs and
        return a callable that takes the same inputs and returns the same output."""
        device = example_args[0].device
        rows = self.batch_size or example_args[0].shape[0]
        args = cast_floats([pad_rows(a[:rows], rows) for a in example_args], self.weight_dtype)

        # Compile a copy: casting must not touch the backbone's weights, and the
        # engine must not share tensors with the weights we offload below.
        prepared = copy.deepcopy(core).eval()
        if self.weight_dtype != torch.float32:
            prepared = prepared.to(self.weight_dtype)

        ctx = self.logger.measure("trt_build", device=device) if self.logger else nullcontext()
        t0 = time.perf_counter()
        with ctx:
            engine = self._compile_or_load(prepared, args, device) if self.use_tensorrt else prepared
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        self.build_time_s = time.perf_counter() - t0

        if self.offload_pytorch:
            del prepared
            offload(core)
        return FixedBatch(engine, rows, input_dtype=self.weight_dtype)

    def _cache_path(self, core, args, device):
        import torch_tensorrt
        key = cache_key(core, args, device, self.precision,
                        {"weights": self.weights, **self._build_options()})
        return self.cache_dir / f"{key}-trt{torch_tensorrt.__version__}.ep"

    @staticmethod
    def _count_segments(engine):
        """Graph pieces Torch-TensorRT made: '_run_on_acc*' run in TensorRT,
        '_run_on_gpu*' fell back to PyTorch. None if the engine doesn't show them
        (engines loaded from the cache don't)."""
        try:
            names = [n for n, _ in engine.named_children()]
        except Exception:
            return None
        counts = {"tensorrt": sum(n.startswith("_run_on_acc") for n in names),
                  "pytorch": sum(n.startswith("_run_on_gpu") for n in names)}
        return counts if any(counts.values()) else None

    def _compile_or_load(self, core, args, device):
        import torch_tensorrt
        self.loaded_from_cache = False
        path = self._cache_path(core, args, device) if self.cache_dir else None
        if path is not None and path.exists():
            try:
                engine = torch_tensorrt.load(str(path)).module()
                self.loaded_from_cache = True
                self.segments = self._count_segments(engine)
                print(f"[TensorRT] Loaded engine from {path}")
                return engine
            except Exception as e:   # version mismatch, corrupt file, ...
                print(f"[TensorRT] Could not load cached engine ({e}); rebuilding")
        print(f"[TensorRT] Building {type(core).__name__.lstrip('_')} engine: precision {self.precision}, "
              f"weights {self.weights}, {args[0].shape[0]} rows per call. This can take a few minutes.")
        # Trace attention through PyTorch's math path. Traced on the GPU, SDPA becomes the
        # flash / memory-efficient kernel, whose output layout makes a following
        # .permute(...).contiguous() a no-op that export drops; Torch-TensorRT (2.8) then
        # swaps the kernel for matmul-softmax-matmul, and the next .view() fails (DINOv2,
        # transformers 4.46). Same math, and the same graph TensorRT gets either way.
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel(SDPBackend.MATH):
            engine = torch_tensorrt.compile(core, ir="dynamo", inputs=args, **self._build_options())
        self.segments = self._count_segments(engine)
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                torch_tensorrt.save(engine, str(path), inputs=args)
            except Exception as e:
                print(f"[TensorRT] Could not save engine to cache ({e})")
        return engine

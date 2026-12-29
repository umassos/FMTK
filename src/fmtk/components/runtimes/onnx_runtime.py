"""ONNX Runtime for FMTK backbones (inference only, experimental).

Exports the backbone's core network to ONNX once, then runs it with ONNX
Runtime: the CUDA execution provider on a GPU, the CPU provider otherwise.
The same .onnx file also runs on CPUs, edge devices and other vendors'
hardware, which is the reason to have this runtime.

    backbone.use_runtime(ONNXRuntime(precision="fp16", batch_size=32, cache_dir="onnx/"))

Precision (runtimes/common.py):
    fp32 / tf32 : the FP32 model; the CUDA provider's TF32 switch is set to match
                  (ONNX Runtime, like TensorRT, would use TF32 by default)
    fp16        : the model converted to FP16 by onnxruntime.transformers.float16,
                  inputs and outputs kept FP32 (keep_io_types)
    bf16        : not supported

Needs `onnx` and `onnxruntime-gpu` (CUDA 12 / cuDNN 9 builds). torch and ONNX
Runtime must share one cuDNN in a process, so on first use this loads torch's
cuDNN libraries before ONNX Runtime looks for its own (see _share_torch_cudnn).

The model is exported for a fixed batch (batch_size); smaller batches are
padded and larger ones chunked, like the other runtimes.
"""
import ctypes
import glob
import os
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from fmtk.components.runtimes.common import FixedBatch, cache_key, check_precision, offload, pad_rows

_NP = {torch.float32: np.float32, torch.float16: np.float16, torch.int64: np.int64,
       torch.int32: np.int32, torch.bool: np.bool_}
_TORCH = {"tensor(float)": torch.float32, "tensor(float16)": torch.float16,
          "tensor(int64)": torch.int64, "tensor(int32)": torch.int32}

_cudnn_shared = False


def _share_torch_cudnn():
    """Load all of torch's cuDNN libraries (pip package nvidia-cudnn) into the
    process. ONNX Runtime's CUDA provider then finds them already loaded,
    instead of mixing in pieces of another cuDNN 9 install, which fails with
    'undefined symbol ... libcudnn_graph.so.9'."""
    global _cudnn_shared
    if _cudnn_shared:
        return
    _cudnn_shared = True
    try:
        import nvidia.cudnn
    except ImportError:
        return               # torch uses a system cuDNN; nothing to share
    lib_dir = os.path.join(list(nvidia.cudnn.__path__)[0], "lib")
    libs = glob.glob(os.path.join(lib_dir, "libcudnn*.so.*"))
    for path in sorted(libs, key=lambda p: "graph" not in p):     # the others depend on graph
        ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)


class _OrtEngine:
    """Runs an ONNX Runtime session on torch tensors. On a GPU, inputs and
    output stay on the device (I/O binding, no copies through the CPU)."""

    def __init__(self, session, device):
        self.session = session
        self.device = device
        self.inputs = [i.name for i in session.get_inputs()]
        out = session.get_outputs()[0]
        self.out_name = out.name
        self.out_shape = tuple(out.shape)        # static: exported for fixed shapes
        self.out_dtype = _TORCH[out.type]
        # The CUDA stream ONNX Runtime was set up to run on (0: its own stream)
        self.stream = torch.cuda.current_stream(device).cuda_stream if device.type == "cuda" else None

    def __call__(self, *args):
        if self.device.type != "cuda":
            feeds = {n: a.cpu().numpy() for n, a in zip(self.inputs, args)}
            return torch.from_numpy(self.session.run([self.out_name], feeds)[0])
        cur = torch.cuda.current_stream(self.device)
        if not self.stream or cur.cuda_stream != self.stream:
            cur.synchronize()            # inputs must be ready before ONNX Runtime's stream reads them
        idx = self.device.index or 0
        args = [a.contiguous() for a in args]    # keep references: ONNX Runtime reads these pointers
        binding = self.session.io_binding()
        for name, a in zip(self.inputs, args):
            binding.bind_input(name, "cuda", idx, _NP[a.dtype], tuple(a.shape), a.data_ptr())
        out = torch.empty(self.out_shape, dtype=self.out_dtype, device=self.device)
        binding.bind_output(self.out_name, "cuda", idx, _NP[self.out_dtype], self.out_shape, out.data_ptr())
        self.session.run_with_iobinding(binding)     # returns once the output is written
        return out


class ONNXRuntime:
    def __init__(self, precision="fp32", batch_size=None, cache_dir=None, opset=17, optimize=None,
                 offload_pytorch=True, logger=None, provider_options=None):
        """
        precision        : "fp32", "tf32" or "fp16" (see the module docstring)
        batch_size       : rows per call (for DINOv2, images). None: the first batch's size.
        cache_dir        : where to save and load exported .onnx files (see common.cache_key).
                           None: export to a temporary directory every time.
        opset            : ONNX opset for torch.onnx.export
        optimize         : None, or the model family for ONNX Runtime's transformer optimizer
                           (onnxruntime.transformers model_type, e.g. "vit", "bert"). It fuses
                           attention, LayerNorm and GELU patterns it recognises, on the FP32
                           export; FP16 conversion comes after, as ONNX Runtime recommends.
        offload_pytorch  : after the session is created, move the backbone's PyTorch weights
                           to CPU (the session has its own copy). use_runtime(None) moves
                           them back. GPU only.
        logger           : fmtk Logger; export + session setup recorded as "onnx_build"
        provider_options : extra CUDA execution provider options
        """
        check_precision(precision, ("fp32", "tf32", "fp16"))
        self.precision = precision
        self.batch_size = batch_size
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.opset = opset
        self.optimize = optimize
        self.offload_pytorch = offload_pytorch
        self.logger = logger
        self.provider_options = provider_options or {}
        self._tmp = None

        # Filled in by compile(), for reporting
        self.build_time_s = None
        self.loaded_from_cache = False
        self.segments = None

    @torch.no_grad()
    def compile(self, core, example_args):
        device = example_args[0].device
        if device.type == "cuda":
            _share_torch_cudnn()
        rows = self.batch_size or example_args[0].shape[0]
        args = [pad_rows(a[:rows], rows).contiguous() for a in example_args]
        core = core.eval()

        ctx = self.logger.measure("onnx_build", device=device) if self.logger else nullcontext()
        t0 = time.perf_counter()
        with ctx:
            path = self._model_path(core, args, device)
            session = self._session(path, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        self.build_time_s = time.perf_counter() - t0

        if self.offload_pytorch and device.type == "cuda":
            offload(core)
        return FixedBatch(_OrtEngine(session, device), rows)

    def _model_path(self, core, args, device):
        """The .onnx file for `core`: from the cache, or freshly exported."""
        import onnxruntime as ort
        model_precision = "fp16" if self.precision == "fp16" else "fp32"   # tf32 runs the fp32 file
        options = {"opset": self.opset}
        if self.optimize:
            options["optimize"] = self.optimize
        if self.cache_dir:
            key = cache_key(core, args, device, model_precision, options)
            path = self.cache_dir / f"{key}-ort{ort.__version__}.onnx"
            if path.exists():
                self.loaded_from_cache = True
                print(f"[ONNX Runtime] Loaded model from {path}")
                return path
            path.parent.mkdir(parents=True, exist_ok=True)
        else:
            self._tmp = tempfile.TemporaryDirectory()
            path = Path(self._tmp.name) / "model.onnx"
        self.loaded_from_cache = False

        print(f"[ONNX Runtime] Exporting {type(core).__name__.lstrip('_')} to ONNX "
              f"(opset {self.opset}, {model_precision}, {args[0].shape[0]} rows per call"
              f"{', transformer optimizer: ' + self.optimize if self.optimize else ''})")
        direct = model_precision == "fp32" and not self.optimize
        fp32_path = path if direct else path.with_name(path.stem + ".fp32tmp.onnx")
        torch.onnx.export(core, tuple(args), str(fp32_path),
                          input_names=[f"input_{i}" for i in range(len(args))], output_names=["output"],
                          opset_version=self.opset, do_constant_folding=True)
        if self.optimize:
            from onnxruntime.transformers.fusion_options import FusionOptions
            from onnxruntime.transformers.optimizer import optimize_model
            fusion = FusionOptions(self.optimize)
            fusion.enable_gelu_approximation = False      # keep exact GELU
            # num_heads/hidden_size 0: the optimizer reads them from the graph
            model = optimize_model(str(fp32_path), model_type=self.optimize, num_heads=0, hidden_size=0,
                                   optimization_options=fusion, use_gpu=device.type == "cuda")
            fused = {k: v for k, v in model.get_fused_operator_statistics().items() if v}
            print(f"[ONNX Runtime] Transformer optimizer fused: {fused}")
            if model_precision == "fp16":
                model.convert_float_to_float16(keep_io_types=True)
            model.save_model_to_file(str(path))
        elif model_precision == "fp16":
            import onnx
            from onnxruntime.transformers.float16 import convert_float_to_float16
            onnx.save(convert_float_to_float16(onnx.load(str(fp32_path)), keep_io_types=True), str(path))
        if not direct:
            fp32_path.unlink()
        return path

    def _session(self, path, device):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 2        # show warnings, e.g. nodes falling back to the CPU
        # The memory pattern pre-allocates one block for the whole run from the second call on,
        # while the arena keeps the first call's blocks: about 600 MB more for DINOv2-base at
        # batch 32 (1,754 vs 1,150 MB), at the same speed. Inputs here have fixed shapes, so it
        # brings nothing.
        so.enable_mem_pattern = False
        if device.type == "cuda":
            opts = {"device_id": device.index or 0,
                    "use_tf32": int(self.precision == "tf32"),
                    # grow GPU memory only as needed, so memory numbers mean something
                    "arena_extend_strategy": "kSameAsRequested"}
            stream = torch.cuda.current_stream(device).cuda_stream
            if stream:
                opts["user_compute_stream"] = str(stream)   # run on torch's stream
            opts.update(self.provider_options)
            providers = [("CUDAExecutionProvider", opts), "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        session = ort.InferenceSession(str(path), so, providers=providers)
        if device.type == "cuda" and "CUDAExecutionProvider" not in session.get_providers():
            raise RuntimeError("ONNX Runtime could not use the GPU (CUDAExecutionProvider failed to load); "
                               "see its error above")
        return session

import copy

import torch

from fmtk.components.runtimes.common import LOW_DTYPE, FixedBatch, offload


def get_model_class(model_type):
    if model_type == 'dinov2':
        from fmtk.components.backbones.dinov2 import DinoV2Model
        return DinoV2Model
    if model_type == 'qwen_text':
        from fmtk.components.backbones.qwen import QwenTextModel
        return QwenTextModel
    raise ValueError(f"Unknown model type: {model_type}")


def get_decoder_class(task_type, decoder_type):
    if task_type == 'classification' and decoder_type == 'linear':
        from fmtk.components.decoders.classification.linear import LinearDecoder
        return LinearDecoder
    raise ValueError(f"Unknown decoder: {task_type}/{decoder_type}")


def get_dataset_class(dataset_type):
    if dataset_type == 'EuroSAT':
        from fmtk.datasetloaders.EuroSAT import EuroSATDataset
        return EuroSATDataset
    if dataset_type == 'sst2':
        from fmtk.datasetloaders.sst2 import SST2Dataset
        return SST2Dataset
    raise ValueError(f"Unknown dataset type: {dataset_type}")


class CastRuntime:
    """Eager PyTorch on a copy of the network cast to fp16, so PyTorch stores fp16
    weights like the other runtimes do at fp16. The fp32 original moves to the CPU."""

    def __init__(self, precision):
        self.precision, self.logger = precision, None

    @torch.no_grad()
    def compile(self, core, example_args):
        device, dtype = example_args[0].device, LOW_DTYPE[self.precision]
        offload(core)                     # cast a CPU copy, then move it (see runtimes/common.py)
        engine = copy.deepcopy(core).eval().to(dtype).to(device)
        return FixedBatch(engine, example_args[0].shape[0], input_dtype=dtype)


def get_runtime(name, precision, cfg):
    """The runtime object for Pipeline.set_runtime, or None for plain PyTorch."""
    if cfg is None:
        return None
    if name == 'pytorch':
        return CastRuntime(precision)
    if name == 'torch_compile':
        from fmtk.components.runtimes.torch_compile import TorchCompileRuntime
        return TorchCompileRuntime(precision=precision, **cfg)
    if name == 'tensorrt':
        from fmtk.components.runtimes.tensorrt import TensorRTRuntime
        return TensorRTRuntime(precision=precision, **cfg)
    if name == 'onnxruntime':
        from fmtk.components.runtimes.onnx_runtime import ONNXRuntime
        return ONNXRuntime(precision=precision, **cfg)
    raise ValueError(f"Unknown runtime: {name}")



def get_generation_runtime(name, cfg):
    """The generation runtime of an LLM pipeline, for Pipeline.set_runtime."""
    from fmtk.components.runtimes import generation as g
    return {'hf': g.HFGenerateRuntime, 'vllm': g.VLLMRuntime, 'sglang': g.SGLangRuntime,
            'trtllm': g.TensorRTLLMRuntime}[name](**cfg)

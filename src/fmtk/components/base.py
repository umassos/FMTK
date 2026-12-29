from abc import ABC, abstractmethod


class RuntimeSupport:
    """Lets a component run its network on a runtime (TensorRT, torch.compile,
    ONNX Runtime; see fmtk.components.runtimes) instead of PyTorch.

    A component supports runtimes by overriding core_module() and calling
    self.run_core(...) from forward() where it used to call its network.
    Users attach a runtime with Pipeline.set_runtime(...).

    No __init__: safe to combine with nn.Module. The compiled network is a
    plain attribute, so it never appears in parameters() or state_dict().
    """
    _runtime = None     # None: the core runs in PyTorch
    _runner = None      # what the runtime compiled; built on the first batch

    def core_module(self):
        """The component's network as an nn.Module: tensors in, tensor out."""
        raise NotImplementedError(f"{type(self).__name__} does not support runtimes yet")

    def use_runtime(self, runtime):
        """Run core_module() with `runtime` instead of PyTorch. The runtime
        compiles on the first batch that reaches run_core(). use_runtime(None)
        goes back to PyTorch."""
        if runtime is not None:
            if getattr(self, "peft_enable", False):
                raise RuntimeError("LoRA adapters are enabled; runtimes are inference-only. "
                                   "Merge the adapter into the weights first.")
            self.core_module()      # fail now, not on the first batch, if unsupported
        if self._runner is not None:
            # The runtime may have moved the PyTorch weights off the GPU.
            self._runner = None
            if getattr(self, "device", None) is not None:
                self.core_module().to(self.device)
        self._runtime = runtime
        return self

    @property
    def runtime(self):
        """The attached runtime, or None."""
        return self._runtime

    def run_core(self, *args):
        """Run the network on already-preprocessed tensors."""
        if self._runtime is None:
            return self.core_module()(*args)
        if getattr(self, "peft_enable", False):
            raise RuntimeError("LoRA was enabled after a runtime was attached; the compiled "
                               "network does not include it. Call use_runtime(None) first.")
        if self._runner is None:
            self._runner = self._runtime.compile(self.core_module(), args)
        return self._runner(*args)


class BaseModel(RuntimeSupport, ABC):
    def __init__(self):
        super().__init__()
        self.model_category = 'tsfm'

    def preprocess(self,batch):
        pass

    def forward(self, batch):
        pass

    def postprocess(self,embedding):
        pass
    # def predict(self, dataloader):
    #     pass
    # def fit(self, dataloader, cfg):
    #     pass

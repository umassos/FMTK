import numpy as np
import torch
import torch.nn as nn
import torch
import torch.nn as nn
from fmtk.components.base import BaseModel
from fmtk.components.decoders.base import BaseVisionDecoder


class LinearDecoder(nn.Module, BaseVisionDecoder):
    def __init__(self, device, cfg):
        super().__init__()
        self.device = device
        head = nn.Linear(in_features=cfg['input_dim'], out_features=cfg['output_dim'])
        layers = nn.Sequential()
        if cfg.get('norm', False):
            layers.add_module('norm', nn.LayerNorm(cfg['input_dim'], eps=cfg.get('norm_eps', 1e-6)))
        if len(layers) == 0:
            # bare Linear keeps the weight/bias keys of existing checkpoints
            self.model = head
        else:
            layers.add_module('head', head)
            self.model = layers
        self.criterion = nn.CrossEntropyLoss()
        self.mode = cfg.get('mode', None)

    def to_device(self):
        self.model.to(self.device)
        self.criterion.to(self.device)
        
    def to_cpu(self):
        self.model.to('cpu')

    def trainable_parameters(self):
        return self.model.parameters()
    
    def preprocess(self,batch_x):
        x=batch_x
        x=x.to(torch.float32).to(self.device)
        if self.mode is not None:
            x = self.select_embeddings(x)
        if x.ndimension() == 4:
            x=x.mean(dim=2)
        if x.ndimension() == 3:
            x=x.mean(dim=1)
        return x
    
    def postprocess(self,embedding):
        pass

    def forward(self, batch_x):
        x=self.preprocess(batch_x)
        # PyTorch by default; TensorRT etc. after Pipeline.set_runtime(..., component="decoder")
        return self.run_core(x)

    def core_module(self):
        return self.model       # the Linear (or LayerNorm + Linear) head
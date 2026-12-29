import torch
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import torch.nn as nn
from tqdm import tqdm
import os
import time
from contextlib import nullcontext
import json
from huggingface_hub import hf_hub_download
from fmtk.embedding_cache import EmbeddingCache
from fmtk.metrics import get_accuracy
from fmtk.utils import AverageMeter

class Pipeline:
    def __init__(self, model_instance,logger=None,checkpoint_root=None):
        self.logger=logger
        self.checkpoint_root = checkpoint_root
        self.model_instance = model_instance
        self.decoders = {}
        self.encoders = {}
        self.active_decoder = None
        self.active_encoder = None
        self.decoder_id=0
        self.adapter_id=0
        self.encoder_id=0
        self.base_dir = os.path.dirname(__file__)
        self.embedding_cache = EmbeddingCache(cache_device='cpu', to_device=self.model_instance.device)

    def add_adapter(self, peft_cfg, load=True, train=True, path=None):
        adapter_name = f'adapter_{self.adapter_id}'
        self.adapter_id += 1
        with (self.logger.measure(f"add_adapter_{path}", device=self.logger.device) if self.logger else nullcontext()):
            # vLLM-backed LLM path: model exposes register_adapter — multi-LoRA
            # is routed per-request via LoRARequest, no HF PEFT wrap on weights.
            if hasattr(self.model_instance, 'register_adapter'):
                if path is None:
                    raise ValueError("vLLM LoRA requires `path` to a saved adapter directory")
                category = self.model_instance.model_category
                adapter_dir = f"{self.base_dir}/../../models/{category}/finetuned/{path}"
                self.model_instance.register_adapter(adapter_name, adapter_dir)
                return adapter_name
            if not train:
                if not self.model_instance.peft_enable:
                    self.model_instance.enable_peft(peft_cfg)
                category = self.model_instance.model_category
                adapter_dir = (
                    f"{self.base_dir}/../../models/{category}/finetuned/{path}/adapter.pth"
                    if path is not None else None
                )
                if adapter_dir is not None and os.path.exists(adapter_dir):
                    self.model_instance.model.load_adapter(adapter_dir, adapter_name=adapter_name)
                else:
                    # Fallback: register a fresh peft adapter slot with random
                    # init (same call the training path uses). Use when the
                    # finetuned checkpoint isn't on disk — e.g. throughput /
                    # latency profiling where output values don't matter.
                    print(f"[Pipeline] No adapter weights at {adapter_dir!r}; "
                          f"random-initializing '{adapter_name}'. Not for accuracy use.")
                    self.model_instance.model.add_adapter(
                        adapter_name=adapter_name, peft_config=peft_cfg,
                    )
                return adapter_name
            # training path
            if self.model_instance.peft_enable:
                self.model_instance.model.add_adapter(adapter_name=adapter_name, peft_config=peft_cfg)
                return adapter_name
            else:
                self.model_instance.enable_peft(peft_cfg)
                return 'default'
        
    def set_adapter(self, adapter_name: str):
        if self.model_instance.peft_enable:
            self.model_instance.model.set_adapter(adapter_name)

    def unload_adapter(self):
        if hasattr(self.model_instance, 'peft_enable') and self.model_instance.peft_enable:
            self.model_instance.model.disable_adapter_layers()

    def set_runtime(self, runtime, component="backbone"):
        """Run a component's network on `runtime` (e.g. TensorRTRuntime,
        TorchCompileRuntime, ONNXRuntime from fmtk.components.runtimes) instead of
        PyTorch. runtime=None goes back to PyTorch.

        component: "backbone", or "decoder" (the active decoder). Give each
        component its own runtime object.

        Runtimes are inference-only: call this after training and after loading
        weights. The network is compiled on the first batch, from the weights the
        component has at that moment. The runtime belongs to the component
        object, so other Pipelines sharing it share the runtime too.
        """
        targets = {"backbone": self.model_instance, "decoder": self.active_decoder}
        if component not in targets:
            raise ValueError(f"component must be one of {list(targets)}, got {component!r}")
        target = targets[component]
        if target is None:
            raise ValueError(f"No active {component} to set a runtime on")
        if not hasattr(target, "use_runtime"):
            raise NotImplementedError(f"{type(target).__name__} does not support runtimes")
        if runtime is not None and getattr(runtime, "logger", "absent") is None:
            runtime.logger = self.logger        # record the build in this Pipeline's log
        target.use_runtime(runtime)
        # Embeddings cached before this point came from the previous runtime.
        self.embedding_cache.clear()



    def add_encoder(self,encoder_obj,load=True,train=True,path=None):
        encoder_name=f'encoder_{self.encoder_id}'
        with (self.logger.measure(f"add_encoder_{path}", device=self.logger.device) if self.logger else nullcontext()):
            self.encoders[encoder_name] = encoder_obj
        self.encoder_id+=1
        if load:
            self.active_encoder = self.encoders[encoder_name]
        return f"{encoder_name}"

    def unload_encoder(self):
        self.active_encoder=None

    def add_decoder(self,decoder_obj,load=True,train=True,path=None):
        """Adds a named decoder to the manager."""
        decoder_name=f"decoder_{self.decoder_id}"
        with (self.logger.measure(f"add_decoder_{path}", device=self.logger.device) if self.logger else nullcontext()):
            if not train:
                if path==None:
                    #randomly init decoder if no path provided. 
                    # This is for testing purposes, not recommended for actual use since the decoder won't be trained at all.
                    print("No path provided for decoder, randomly initializing. This is not recommended for actual use since the decoder won't be trained at all.")
                    self.decoders[decoder_name]= decoder_obj
                else:
                    self.decoders[decoder_name]= decoder_obj
                    category = self.model_instance.model_category
                    decoder_file=f"{self.base_dir}/../../models/{category}/finetuned/{path}/decoder.pth"
                    if not os.path.exists(decoder_file):
                        try:
                            decoder_file = hf_hub_download(repo_id="umass-lass/fmtk-decoder-zoo",
                                                        filename=f"decoder.pth",
                                                        subfolder=f"{path}",
                                                        local_dir=f"{self.base_dir}/../../models/{category}/finetuned",
                                                        token=open(f"{self.base_dir}/../../hf-token.txt").read().strip())
                        except Exception as e:
                            raise ValueError(f"Decoder file not found at {decoder_file}")
                    self.decoders[decoder_name].model.load_state_dict(torch.load(f"{decoder_file}"))

            else:
                self.decoders[decoder_name] = decoder_obj
            self.decoder_id+=1
            if load:
                if hasattr(decoder_obj,'to_device'):
                    decoder_obj.to_device()
                self.active_decoder = self.decoders[decoder_name]
        return f"{decoder_name}"

    def load_decoder(self,decoder_id,swap=False):
        """Sets the active decoder for future predict/train."""        
        if decoder_id not in self.decoders:
            raise ValueError(f"decoder {decoder_id} not found. Available: {list(self.decoders.keys())}")
        with (self.logger.measure("load_decoder", device=self.logger.device) if self.logger else nullcontext()):
            if swap:
                if self.active_decoder is not None:
                    self.active_decoder.to_cpu()
                self.decoders[decoder_id].to_device()

            self.active_decoder = self.decoders[decoder_id]

    def unload_decoder(self):
        self.active_decoder=None

    def _checkpoint_dir(self, path):
        """Returns the folder holding a path's weights and checkpoints, creating it if needed."""
        category = self.model_instance.model_category
        if self.checkpoint_root is not None:
            d = f"{self.checkpoint_root}/{category}/{path}"
        else:
            d = f"{self.base_dir}/../../models/{category}/finetuned/{path}"
        os.makedirs(d, exist_ok=True)
        return d

    def _save_checkpoint(self, path, kind, epoch, optimizer, scheduler, best_metric, run_id, parts_to_train):
        """Saves training state to {kind}_checkpoint.pt."""
        state = {
            "epoch": epoch,
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "best_metric": best_metric,
            "run_id": run_id,
        }
        if 'decoder' in parts_to_train:
            state["decoder_state"] = self.active_decoder.model.state_dict()
        if 'encoder' in parts_to_train:
            state["encoder_state"] = self.active_encoder.model.state_dict()
        if 'adapter' in parts_to_train:
            state["adapter_state"] = {n: p.detach() for n, p in self.model_instance.model.named_parameters() if p.requires_grad}
        torch.save(state, f"{self._checkpoint_dir(path)}/{kind}_checkpoint.pt")

    def _load_checkpoint(self, path, kind):
        """Reads {kind}_checkpoint.pt."""
        ckpt_path = f"{self._checkpoint_dir(path)}/{kind}_checkpoint.pt"
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"No {kind} checkpoint found at {ckpt_path}")
        return torch.load(ckpt_path, map_location="cpu")

    def load_best_checkpoint(self, path, trains_decoder=True, trains_encoder=False, trains_adapter=False):
        """Loads the best checkpoint's weights into the active components."""
        checkpoint = self._load_checkpoint(path, "best")
        if trains_decoder and "decoder_state" in checkpoint:
            self.active_decoder.model.load_state_dict(checkpoint["decoder_state"])
        if trains_encoder and "encoder_state" in checkpoint:
            self.active_encoder.model.load_state_dict(checkpoint["encoder_state"])
        if trains_adapter and "adapter_state" in checkpoint:
            self.model_instance.model.load_state_dict(checkpoint["adapter_state"], strict=False)
        return checkpoint

    def checkpoint_run_id(self, path, kind="last"):
        """Returns the tracking run id stored in a checkpoint."""
        return self._load_checkpoint(path, kind).get("run_id")

    def train(self, train_loader, val_loader=None, parts_to_train=['decoder'],cfg=None,path=None,
              metric_fn=None, ml_logger=None, resume_from=None):
        trains_decoder = 'decoder' in parts_to_train
        trains_adapter = 'adapter' in parts_to_train
        trains_encoder = 'encoder' in parts_to_train

        if resume_from is not None and trains_adapter:
            raise ValueError("resume_from is not supported when 'adapter' is in parts_to_train.")

        # Runtimes are inference-only. Training the adapter or the encoder needs
        # gradients through the backbone; training the decoder, through the decoder.
        encoder_backprops = (trains_encoder and self.active_encoder is not None
                             and not hasattr(self.active_encoder, 'fit'))
        needs_grad = {"backbone": trains_adapter or encoder_backprops, "decoder": trains_decoder}
        for component, obj in (("backbone", self.model_instance), ("decoder", self.active_decoder)):
            if needs_grad[component] and getattr(obj, "runtime", None) is not None:
                raise RuntimeError(f"The {component} has a runtime attached, and runtimes are inference-only. "
                                   f"Call set_runtime(None, component='{component}') before training, "
                                   f"and set it again afterwards.")

        param_groups = []
        if self.active_encoder is not None:
            if trains_encoder:
                if hasattr(self.active_encoder,'fit'):
                    train_loader=self.active_encoder.fit(train_loader)
                else:
                    encoder_params = list(self.active_encoder.trainable_parameters())
                    if len(encoder_params):
                        param_groups.append({"params": encoder_params, "lr": cfg['lr']})
                    if hasattr(self.active_decoder,'fit'):
                        "Has own fit non differentiable"
                        raise ValueError("Need differentiable decoder as attached encoder. Because how will backward propagation happen")
            else:
                train_loader = self._encoder_loader(train_loader, cfg)
        if trains_adapter:
            adapter_params = list(self.model_instance.adapter_trainable_parameters())
            param_groups.append({"params": adapter_params, "lr": cfg.get('adapter_lr', cfg['lr'])})
            if self.active_decoder and hasattr(self.active_decoder, 'fit'):
                raise ValueError("Need differentiable decoder as attached adapter. Because how will backward propagation happen")
        if trains_decoder:
            if hasattr(self.active_decoder,'fit'):
                print("[Trainer] Extracting test embeddings...")
                with (self.logger.measure("train", device=self.logger.device) if self.logger else nullcontext()):
                    train_loader = self._embed_loader(train_loader, cfg)
                    if hasattr(self.active_decoder, "requires_model") and self.active_decoder.requires_model:
                        self.active_decoder.fit(self.model_instance.model, train_loader,cfg)
                        return
                    else:
                        print("Finetuning decoder with own fit")
                        self.active_decoder.fit(train_loader,cfg)
                        return
            else:
                dec_params = list(self.active_decoder.trainable_parameters())
                if len(dec_params):
                    param_groups.append({"params": dec_params, "lr": cfg.get('decoder_lr', cfg['lr'])})

        # 1. If only training decoder, and 2. use_cache is True, then use cache
        use_cache = (
            trains_decoder
            and not trains_adapter
            and not trains_encoder
            and cfg.get("use_cache", False)
        )
        with (self.logger.measure("train", device=self.logger.device) if self.logger else nullcontext()):
            optimizer = torch.optim.Adam(param_groups)
            if self.active_decoder is None:
                # No decoder — generative model (VLM) trains via its own loss (e.g. causal LM)
                # AMP GradScaler keeps optimizer state in fp32, avoids float16 overflow
                scaler = torch.cuda.amp.GradScaler()
                for _ in range(cfg['epochs']):
                    for batch in tqdm(train_loader):
                        optimizer.zero_grad()
                        with torch.cuda.amp.autocast():
                            loss = self.model_instance.train_step(batch)
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
            else:
                self._train_decoder(train_loader, val_loader, optimizer, parts_to_train, cfg, path, use_cache, metric_fn, ml_logger, resume_from)

        final_dir = self._checkpoint_dir(path)
        if trains_decoder:
            torch.save(self.active_decoder.model.state_dict(), f"{final_dir}/decoder.pth")
        if trains_encoder:
            torch.save(self.active_encoder.model.state_dict(), f"{final_dir}/encoder.pth")
        if trains_adapter:
            self.model_instance.model.save_pretrained(f"{final_dir}/adapter.pth")
        if path is not None and self.logger is not None:
            summary_metrics = self.logger.summary()
            summary_path = f"{final_dir}/pipeline.json"
            with open(summary_path, 'w') as f:
                json.dump(summary_metrics,f, indent=2)

    def _train_decoder(self, train_loader, val_loader, optimizer, parts_to_train, cfg, path, use_cache, metric_fn, ml_logger, resume_from):
        """Runs the decoder training loop with validation, checkpointing and tracker logging."""
        if val_loader is not None and metric_fn is None:
            metric_fn = get_accuracy
        criterion = getattr(self.active_decoder, "criterion")

        scheduler = None
        min_lr = cfg['lr']
        if cfg.get('scheduler'):
            sc = cfg['scheduler']
            if sc['type'] == 'cosine':
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=sc['T_max'], eta_min=sc.get('eta_min', 0))
                min_lr = sc.get('eta_min', 0)
            else:
                raise ValueError(f"Unsupported scheduler type: {sc['type']}")

        start_epoch = 0
        best_metric = None
        continues_run = False
        if resume_from is not None:
            checkpoint = self._load_checkpoint(path, resume_from)
            if 'decoder' in parts_to_train and "decoder_state" in checkpoint:
                self.active_decoder.model.load_state_dict(checkpoint["decoder_state"])
            if 'encoder' in parts_to_train and "encoder_state" in checkpoint:
                self.active_encoder.model.load_state_dict(checkpoint["encoder_state"])
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            if scheduler is not None and checkpoint.get("scheduler_state") is not None:
                scheduler.load_state_dict(checkpoint["scheduler_state"])
            start_epoch = checkpoint["epoch"] + 1
            best_metric = checkpoint.get("best_metric")
            continues_run = ml_logger is not None and checkpoint.get("run_id") == ml_logger.run_id

        log_interval = cfg.get('log_interval', 1)
        eval_metric_name = cfg.get('eval_metric', 'val_metric')

        if ml_logger is not None and not continues_run:
            ml_logger.log_params({
                "batch_size": cfg.get('batch_size'),
                "epochs": cfg['epochs'],
                "starting_lr": cfg['lr'],
                "min_lr": min_lr,
                "num_train_samples": len(train_loader.dataset),
                "num_test_samples": len(val_loader.dataset) if val_loader is not None else 0,
                "parts_to_train": ",".join(parts_to_train),
                "eval_metric": eval_metric_name,
                "log_interval": log_interval,
            })

        for epoch in range(start_epoch, cfg['epochs']):
            epoch_start = time.time()
            losses_m = AverageMeter()
            data_time_m = AverageMeter()
            update_time_m = AverageMeter()
            updates_per_epoch = len(train_loader)

            pbar = tqdm(train_loader)
            end = time.time()
            for update_idx, batch in enumerate(pbar):
                data_time_m.update(time.time() - end)

                optimizer.zero_grad()
                x, y = batch["x"], batch["y"]
                idx = batch.get("idx", None)
                mask = batch.get("mask", None)
                logits = self.forward(x, mask, use_cache=use_cache, idx=idx)
                if (hasattr(self.active_decoder, "requires_model") and self.active_decoder.requires_model and hasattr(self.model_instance.model, "normalizer")):
                    logits = self.model_instance.model.normalizer(x=logits, mode="denorm")
                if isinstance(criterion, (nn.MSELoss, nn.L1Loss, nn.SmoothL1Loss)):
                    logits = logits.float()
                    y = y.to(self.active_decoder.device).float()
                elif isinstance(criterion, (nn.CrossEntropyLoss)):
                    y = y.to(self.active_decoder.device)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()

                batch_size = x.shape[0] if hasattr(x, "shape") else len(x)
                losses_m.update(loss.item(), batch_size)
                update_time_m.update(time.time() - end)
                end = time.time()

                pbar.set_description(
                    f'Train: {epoch} [{update_idx:>4d}/{updates_per_epoch} '
                    f'({100. * update_idx / max(updates_per_epoch - 1, 1):>3.0f}%)]  '
                    f'Loss: {losses_m.val:#.3g} ({losses_m.avg:#.3g})  '
                    f'Time: {update_time_m.val:.3f}s ({update_time_m.avg:.3f}s)  '
                    f'LR: {optimizer.param_groups[0]["lr"]:.3e}  '
                    f'Data: {data_time_m.val:.3f} ({data_time_m.avg:.3f})'
                )

            if scheduler is not None:
                scheduler.step()

            if ((epoch + 1) % log_interval != 0) and (epoch != cfg['epochs'] - 1):
                continue

            val_metric = None
            if val_loader is not None:
                with torch.no_grad():
                    val_labels, val_preds = self.predict(val_loader, cfg)
                val_metric = float(metric_fn(val_labels, val_preds))

            if ml_logger is not None:
                metrics = {
                    "train_loss": losses_m.avg,
                    "lr": optimizer.param_groups[0]['lr'],
                    "epoch_time_sec": time.time() - epoch_start,
                    "update_time_sec_avg": update_time_m.avg,
                    "data_time_sec_avg": data_time_m.avg,
                }
                if val_metric is not None:
                    metrics[eval_metric_name] = val_metric
                ml_logger.log_metrics(metrics, step=epoch)

            # select_best_by="train_loss" picks the best checkpoint by train loss instead of val metric
            if cfg.get('select_best_by', 'val') == 'train_loss' or val_metric is None:
                compare_metric, compare_mode = losses_m.avg, 'min'
            else:
                compare_metric, compare_mode = val_metric, cfg.get('metric_mode', 'max')
            is_best = (
                best_metric is None
                or (compare_mode == 'max' and compare_metric > best_metric)
                or (compare_mode == 'min' and compare_metric < best_metric)
            )
            if is_best:
                best_metric = compare_metric

            if path is not None:
                run_id = ml_logger.run_id if ml_logger is not None else None
                if is_best:
                    self._save_checkpoint(path, "best", epoch, optimizer, scheduler, best_metric, run_id, parts_to_train)
                self._save_checkpoint(path, "last", epoch, optimizer, scheduler, best_metric, run_id, parts_to_train)

    def set_eval_mode(self):
        model = self.model_instance
        # Chronos has nested `.model.model`
        if hasattr(model, "model") and hasattr(model.model, "model"):
            model.model.model.eval()
        # PaPaGei / ResNet-style (just one .model)
        elif hasattr(model, "model") and isinstance(model.model, torch.nn.Module):
            model.model.eval()
        # Direct nn.Module
        elif isinstance(model, torch.nn.Module):
            model.eval()
        else:
            return
        # When peft is enabled, also eval the PeftModel wrapper itself.
        # The branches above skip past it (down to the inner base model),
        # which leaves PeftModel in training mode — peft then refuses
        # `adapter_names` dispatch with a ValueError.
        if getattr(model, "peft_enable", False) and isinstance(getattr(model, "model", None), torch.nn.Module):
            model.model.eval()
    
    def forward(self,x,mask=None,use_cache=False,idx=None):
        if self.active_encoder is not None:
            x= self.active_encoder.forward(x)
        self.set_eval_mode()
        
        if use_cache and idx is not None:
            # TODO: Add functionality to partially use cache
            # if only some of the idx are present
            if self.embedding_cache.contains(idx):  # currently all idx need to be present in the cache
                feats = self.embedding_cache.get(idx)
            else:
                feats = self.model_instance.forward(x, mask)
                self.embedding_cache.put(idx, feats)
        else:
            feats = self.model_instance.forward(x, mask)
    
        logits = self.active_decoder.forward((feats))
        return logits 

    def predict(self, test_loader, cfg):
        if self.active_decoder is not None:
            if hasattr(self.active_decoder,'predict'):
                with (self.logger.measure("predict", device=self.logger.device) if self.logger else nullcontext()):
                    if self.active_encoder is not None:
                        test_loader = self._encoder_loader(test_loader, cfg)
                    print("[Trainer] Extracting test embeddings...")
                    test_embed_loader = self._embed_loader(test_loader, cfg)
                    if hasattr(self.active_decoder, "requires_model") and self.active_decoder.requires_model:
                        return self.active_decoder.predict(self.model_instance.model, test_embed_loader)
                    else:
                        return self.active_decoder.predict(test_embed_loader)

            else:
                preds=[]
                labels=[]
                for batch in tqdm(test_loader):
                    x, y = batch["x"], batch["y"]
                    mask = batch.get("mask", None)
                    with (self.logger.measure("predict", device=self.logger.device) if self.logger else nullcontext()):
                        logits=self.forward(x,mask)
                        if isinstance(self.active_decoder.criterion, (nn.CrossEntropyLoss)):
                            logits = torch.argmax(logits, dim=1)
                        if (hasattr(self.active_decoder, "requires_model") and self.active_decoder.requires_model and hasattr(self.model_instance.model, "normalizer")):
                            logits = self.model_instance.model.normalizer(x=logits, mode="denorm")
                        preds.append(logits.detach().cpu().numpy())
                    labels.append(y.numpy())
                return np.concatenate(labels), np.concatenate(preds)
        else:
            preds, labels = [], []
            self.set_eval_mode()
            is_llm = getattr(self.model_instance, 'model_category', None) == 'llm'
            for batch in tqdm(test_loader):
                y = batch['y']
                x = (batch.get('x', None), batch.get('question', None))
                with (self.logger.measure("predict", device=self.logger.device) if self.logger else nullcontext()):
                    autocast_ctx = nullcontext() if is_llm else torch.cuda.amp.autocast()
                    with torch.no_grad(), autocast_ctx:
                        output = self.model_instance.forward(x, None)
                    preds.extend(output)

                if self.logger:
                    if batch.get('question', None) is not None:
                        self.logger.log_vlm_sample(
                            prompt_tokens=len(batch['question'][0].split()),
                            gen_tokens=len(output[0].split()),
                        )

                labels.extend(y.tolist() if isinstance(y, torch.Tensor) else list(y))

            return np.array(labels, dtype=object), np.array(preds, dtype=object)

    def _encoder_loader(self, dataloader, cfg):
        xs=[]
        ys=[]
        for batch in dataloader:
            x,y= self.active_encoder.forward(batch)
            xs.append(x)
            ys.append(y)
        tensor_dataset = torch.utils.data.TensorDataset(torch.tensor(x),torch.tensor(y))
        return torch.utils.data.DataLoader(tensor_dataset, batch_size=cfg['batch_size'], shuffle=cfg['shuffle'])

    def _embed_loader(self, dataloader, cfg):
        """
        Uses model_instance.predict() to extract embedding tensors and wraps them into a DataLoader.
        Returns: new DataLoader with (embedding, label) tensors
        """

        x, y = self.model_instance.predict(dataloader)
        tensor_dataset = torch.utils.data.TensorDataset(torch.tensor(x),torch.tensor(y))
        return torch.utils.data.DataLoader(tensor_dataset, batch_size=cfg['batch_size'], shuffle=cfg['shuffle'])

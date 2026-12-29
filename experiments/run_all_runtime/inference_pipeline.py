import csv
import os

import torch
from torch.utils.data import DataLoader

from component_loader import (get_model_class, get_decoder_class, get_dataset_class, get_runtime,
                              get_generation_runtime)
from config import *
from fmtk.logger import Logger
from fmtk.metrics import get_accuracy
from fmtk.pipeline import Pipeline
from fmtk.utils import control_randomness

BUILD_SECTIONS = ("trt_build", "onnx_build", "compile_build")   # what the runtimes log their build as
LOAD_SECTIONS = ("hf_load", "vllm_load", "sglang_load", "trtllm_load")                        # what the generation runtimes log loading as


class InferencePipeline:
    def __init__(self, task_name, task_info, pipeline, log_file):
        self.backbone_cfg = backbones[pipeline['backbone']]
        self.dataset_cfg = datasets[task_info['datasets'][0]]
        self.task_cfg = task_info
        self.task_name = task_name
        self.pipeline = pipeline
        self.device = device
        self.log_file = log_file
        control_randomness(13)

        dataset_class = get_dataset_class(self.dataset_cfg['dataset_type'])
        self.dataset_instance_test = dataset_class(self.dataset_cfg, self.task_cfg, split='test')

    def run(self):
        if self.task_cfg['task_type'] == 'sentiment':
            return self.run_llm()
        runtime, precision = self.pipeline['runtime'], self.pipeline['precision']
        print(f"Running {self.pipeline['backbone']} on {runtime} {precision}, task {self.task_name}")
        logger = Logger(self.device, 'log')              # before the model: GPU memory is measured from here
        with logger.measure("backbone", device=logger.device):
            fm_instance = get_model_class(self.backbone_cfg['model_type'])(
                self.device, self.backbone_cfg['model_name'], self.backbone_cfg.get('model_config', {}))
        P = Pipeline(fm_instance, logger=logger)
        gpu_name = torch.cuda.get_device_name(0)

        for path in self.pipeline['paths']:
            decoder_cfg = decoders[path['decoder']]
            decoder_class = get_decoder_class(self.task_cfg['task_type'], decoder_cfg['decoder_type'])
            P.add_decoder(decoder_class(**decoder_cfg['decoder_config']), load=True, train=False, path=path['path'])

            # The one line this study is about: run the backbone on another runtime
            P.set_runtime(get_runtime(runtime, precision, runtimes[runtime][precision]))

            batch_size = self.task_cfg['inference_config']['batch_size']
            dataloader_test = DataLoader(self.dataset_instance_test, batch_size=batch_size,
                                         shuffle=self.task_cfg['inference_config']['shuffle'])
            with torch.no_grad():
                P.forward(next(iter(dataloader_test))['x'])      # build / compile / load, before timing
                with logger.measure("inference_total", device=logger.device):
                    labels_raw, preds_raw = P.predict(dataloader_test, cfg=self.task_cfg['inference_config'])

            summary = logger.summary()
            build = next((summary[s] for s in BUILD_SECTIONS if s in summary), {})
            inference_ms = summary['predict']['wall time']       # mean per batch
            metrics = {
                "backbone":               self.pipeline['backbone'],
                "decoder":                decoder_cfg['decoder_type'],
                "runtime":                runtime,
                "precision":              precision,
                "dataset_name":           self.task_cfg['datasets'][0],
                "device":                 gpu_name,
                "task_name":              self.task_name,
                "inference_batch_size":   batch_size,
                "metric":                 "accuracy",
                "result":                 get_accuracy(labels_raw, preds_raw),
                "backbone load time(ms)": summary['backbone'].get('wall time', 0),
                "build time(ms)":         build.get('wall time'),
                "inference time(ms)":     inference_ms,
                "throughput(samples/s)":  1000 * batch_size / inference_ms,
                "gpu memory(MB)":         summary['predict'].get('gpu memory'),
                "inference mem peak(MB)": summary['predict']['gpu peak'],
                "inference energy(mJ)":   summary['predict'].get('gpu energy'),
                "avg_gpu_usage_percent":  summary['predict'].get('avg gpu util pct', 0),
            }

            write_header = not os.path.exists(self.log_file)
            with open(self.log_file, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=metrics.keys())
                if write_header:
                    writer.writeheader()
                writer.writerow(metrics)
            print({k: metrics[k] for k in ("runtime", "precision", "result", "throughput(samples/s)", "gpu memory(MB)")})

    def run_llm(self):
        """A text LLM on SST-2: same model and prompts, generated by HF or vLLM."""
        runtime, bs = self.pipeline['runtime'], self.pipeline['batch_size']
        batch_size = len(self.dataset_instance_test) if bs == 'all' else bs
        print(f"Running {self.pipeline['backbone']} on {runtime} batch {bs}, task {self.task_name}")
        logger = Logger(self.device, 'log')              # before the model: GPU memory is measured from here
        with logger.measure("backbone", device=logger.device):   # tokenizer only: weights load with the runtime
            fm_instance = get_model_class(self.backbone_cfg['model_type'])(
                self.device, self.backbone_cfg['model_name'], self.backbone_cfg.get('model_config', {}))
        P = Pipeline(fm_instance, logger=logger)
        gpu_name = torch.cuda.get_device_name(0)

        # The one line this study is about: generate with another runtime
        P.set_runtime(get_generation_runtime(runtime, generation_runtimes[runtime]))

        dataloader_test = DataLoader(self.dataset_instance_test, batch_size=batch_size,
                                     shuffle=self.task_cfg['inference_config']['shuffle'])
        # load the weights and warm up on one prompt, before timing
        fm_instance.forward((None, [self.dataset_instance_test[0]['question']]))
        fm_instance.prompt_tokens = fm_instance.generated_tokens = 0
        with logger.measure("inference_total", device=logger.device):
            labels_raw, preds_raw = P.predict(dataloader_test, cfg=self.task_cfg['inference_config'])

        summary = logger.summary()
        load = next((summary[s] for s in LOAD_SECTIONS if s in summary), {})
        n = len(self.dataset_instance_test)
        predict_s = summary['predict']['wall time'] * len(dataloader_test) / 1000   # all predict batches
        metrics = {
            "backbone":                self.pipeline['backbone'],
            "runtime":                 runtime,
            "dataset_name":            self.task_cfg['datasets'][0],
            "device":                  gpu_name,
            "task_name":               self.task_name,
            "inference_batch_size":    bs,
            "metric":                  "accuracy",
            "result":                  get_accuracy(labels_raw, preds_raw),
            "load time(ms)":           load.get('wall time'),
            "inference time(ms)":      summary['predict']['wall time'],      # mean per batch
            "latency per request(ms)": 1000 * predict_s / n,
            "throughput(requests/s)":  n / predict_s,
            "throughput(tokens/s)":    fm_instance.generated_tokens / predict_s,
            "prompt tokens":           fm_instance.prompt_tokens,
            "generated tokens":        fm_instance.generated_tokens,
            "gpu memory(MB)":          summary['predict'].get('gpu memory'),
            "inference energy(mJ)":    summary['predict'].get('gpu energy'),
            "avg_gpu_usage_percent":   summary['predict'].get('avg gpu util pct', 0),
        }
        write_header = not os.path.exists(self.log_file)
        with open(self.log_file, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=metrics.keys())
            if write_header:
                writer.writeheader()
            writer.writerow(metrics)
        print({k: metrics[k] for k in ("backbone", "runtime", "inference_batch_size", "result",
                                       "throughput(requests/s)", "throughput(tokens/s)", "gpu memory(MB)")})

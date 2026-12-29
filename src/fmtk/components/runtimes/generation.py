"""Generation runtimes: how a text LLM backbone loads its weights and generates.

The vision runtimes in this package compile the backbone's nn.Module. An LLM
engine like vLLM cannot take a module: it loads the weights itself and runs
its own generation loop. So for LLMs the backbone keeps everything about the
model (model id, tokenizer, chat template, decoding) and the runtime does only

    load(model_id, device, cache_dir)
    generate(prompt_ids, max_new_tokens) -> generated ids, one list per prompt

Token ids, not text, cross the boundary: every runtime gets exactly the same
input tokens, and the backbone decodes every runtime's output the same way.
Generation is greedy in every runtime, with the repetition penalty of the
model's generation_config (HF generate() applies it even when greedy).

    P.set_runtime(VLLMRuntime())    # default, without a runtime: HFGenerateRuntime

Runtimes: HFGenerateRuntime, VLLMRuntime, SGLangRuntime, TensorRTLLMRuntime.
vLLM, SGLang and TensorRT-LLM pin different torch versions: each needs its own
environment, and is imported only when used.

Weights load on the first generate() call; with a logger the load is recorded
as section "<name>_load" (hf_load, vllm_load, sglang_load, trtllm_load).
"""
import hashlib
import json
import os
from contextlib import nullcontext

import torch

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def local_weights(model_id, cache_dir=None):
    """Local folder of the model's Hugging Face checkpoint (downloaded once into
    cache_dir), so every engine loads the same files."""
    if os.path.isdir(model_id):
        return model_id
    from huggingface_hub import snapshot_download
    return snapshot_download(model_id, cache_dir=cache_dir)


def kv_cache_tokens(model_path, kv_cache_bytes, dtype="bfloat16"):
    """How many tokens of KV cache fit in kv_cache_bytes, for engines that size
    their KV cache in tokens (SGLang, TensorRT-LLM) or blocks of tokens (vLLM
    before it had kv_cache_memory_bytes) rather than bytes."""
    from transformers import AutoConfig
    c = AutoConfig.from_pretrained(model_path)
    head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    bytes_per_token = 2 * c.num_hidden_layers * c.num_key_value_heads * head_dim * DTYPES[dtype].itemsize
    return int(kv_cache_bytes // bytes_per_token)


def repetition_penalty(model_path):
    """The repetition penalty HF generate() applies for this model (1.0 if none)."""
    from transformers import GenerationConfig
    try:
        return GenerationConfig.from_pretrained(model_path).repetition_penalty or 1.0
    except OSError:
        return 1.0


class HFGenerateRuntime:
    """Hugging Face transformers: model.generate(), one prompt at a time."""
    name = "hf"

    def __init__(self, dtype="bfloat16", logger=None):
        self.dtype = dtype
        self.logger = logger
        self.model = None

    def load(self, model_id, device, cache_dir=None):
        from transformers import AutoModelForCausalLM
        ctx = self.logger.measure("hf_load", device=device) if self.logger else nullcontext()
        with ctx:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, cache_dir=cache_dir, torch_dtype=DTYPES[self.dtype],
                device_map={"": device}).eval()
        self.device = device

    @torch.no_grad()
    def generate(self, prompt_ids, max_new_tokens, pad_token_id=None):
        out = []
        for ids in prompt_ids:
            x = torch.tensor([ids], device=self.device)
            y = self.model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                                    max_new_tokens=max_new_tokens, do_sample=False,
                                    pad_token_id=pad_token_id)
            out.append(y[0, len(ids):].tolist())
        return out

    def unload(self):
        self.model = None


class VLLMRuntime:
    """vLLM offline engine (vllm.LLM): the whole batch goes to the engine in one
    call, and its scheduler batches the requests continuously (a finished
    request's slot goes to the next waiting one at the next step).

    GPU memory: vLLM reserves its KV cache up front. kv_cache_memory_bytes fixes
    it (same budget for every model); without it vLLM takes
    gpu_memory_utilization of the whole GPU. vLLM versions without that option
    (0.10.0) get the same budget as a number of KV cache blocks.
    """
    name = "vllm"

    def __init__(self, dtype="bfloat16", kv_cache_memory_bytes=None, gpu_memory_utilization=0.9,
                 max_model_len=2048, max_num_seqs=256, enforce_eager=False, logger=None,
                 **engine_kwargs):
        self.engine_args = dict(dtype=dtype, gpu_memory_utilization=gpu_memory_utilization,
                                max_model_len=max_model_len, max_num_seqs=max_num_seqs,
                                enforce_eager=enforce_eager, **engine_kwargs)
        self.kv_cache_memory_bytes = kv_cache_memory_bytes
        self.logger = logger
        self.llm = None

    def _kv_cache_args(self, model_id, cache_dir):
        """The engine argument that caps the KV cache, for the installed vLLM."""
        if self.kv_cache_memory_bytes is None:
            return {}
        from vllm import EngineArgs
        if "kv_cache_memory_bytes" in EngineArgs.__dataclass_fields__:
            return {"kv_cache_memory_bytes": int(self.kv_cache_memory_bytes)}
        tokens = kv_cache_tokens(local_weights(model_id, cache_dir), self.kv_cache_memory_bytes,
                                 self.engine_args["dtype"])
        block_size = self.engine_args.get("block_size") or 16      # tokens per block, vLLM's default on GPUs
        return {"num_gpu_blocks_override": tokens // block_size}

    def load(self, model_id, device, cache_dir=None):
        from vllm import LLM
        if torch.device(device).index not in (None, 0):
            raise ValueError("VLLMRuntime runs on the first visible GPU: choose it with "
                             "CUDA_VISIBLE_DEVICES and pass device='cuda:0'")
        ctx = self.logger.measure("vllm_load", device=device) if self.logger else nullcontext()
        with ctx:
            self.llm = LLM(model=model_id, download_dir=cache_dir, **self.engine_args,
                           **self._kv_cache_args(model_id, cache_dir))

    def generate(self, prompt_ids, max_new_tokens, pad_token_id=None):
        from vllm import SamplingParams, TokensPrompt
        # Greedy, with the repetition penalty of the model's generation_config,
        # as HF generate() applies it even when greedy (Qwen2.5-Instruct: 1.05)
        rep = getattr(self.llm.get_default_sampling_params(), "repetition_penalty", 1.0)
        params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, repetition_penalty=rep)
        outputs = self.llm.generate([TokensPrompt(prompt_token_ids=ids) for ids in prompt_ids],
                                    params, use_tqdm=False)
        return [list(o.outputs[0].token_ids) for o in outputs]   # same order as the prompts

    def unload(self):
        self.llm = None


class SGLangRuntime:
    """SGLang offline engine (sglang.Engine): like vLLM, the whole batch goes in
    one call and the scheduler batches the requests continuously.

    kv_cache_memory_bytes caps the KV cache (SGLang counts it in tokens: the
    tokens that fit in this many bytes). radix_cache=False turns off the reuse
    of shared prompt prefixes, so every request computes its whole prompt.
    """
    name = "sglang"

    def __init__(self, dtype="bfloat16", kv_cache_memory_bytes=None, radix_cache=False,
                 context_length=2048, max_running_requests=256, cuda_graph=True, logger=None,
                 **engine_kwargs):
        self.dtype, self.kv_cache_memory_bytes = dtype, kv_cache_memory_bytes
        self.engine_args = dict(dtype=dtype, disable_radix_cache=not radix_cache,
                                context_length=context_length,
                                max_running_requests=max_running_requests,
                                skip_tokenizer_init=True,      # token ids in and out (0.4.10 returns only text otherwise)
                                disable_cuda_graph=not cuda_graph, log_level="error", **engine_kwargs)
        self.logger = logger
        self.engine = None

    def load(self, model_id, device, cache_dir=None):
        import sglang
        ctx = self.logger.measure("sglang_load", device=device) if self.logger else nullcontext()
        with ctx:
            path = local_weights(model_id, cache_dir)
            args = dict(self.engine_args)
            if self.kv_cache_memory_bytes is not None:
                args["max_total_tokens"] = kv_cache_tokens(path, self.kv_cache_memory_bytes, self.dtype)
            self.engine = sglang.Engine(model_path=path, base_gpu_id=torch.device(device).index or 0, **args)
            self.rep = repetition_penalty(path)

    def generate(self, prompt_ids, max_new_tokens, pad_token_id=None):
        params = {"temperature": 0.0, "max_new_tokens": max_new_tokens, "repetition_penalty": self.rep}
        outputs = self.engine.generate(input_ids=[list(i) for i in prompt_ids], sampling_params=params)
        return [list(o["output_ids"]) for o in outputs]

    def unload(self):
        if self.engine is not None:
            self.engine.shutdown()
        self.engine = None


class TensorRTLLMRuntime:
    """TensorRT-LLM with the TensorRT engine backend: the model is compiled into
    a TensorRT engine (minutes), saved under cache_dir, and loaded from there on
    later runs. The whole batch goes in one call; the engine's scheduler batches
    the requests continuously (in-flight batching).

    kv_cache_memory_bytes caps the KV cache (in tokens: the tokens that fit in
    this many bytes). block_reuse=False turns off the reuse of shared prompt
    prefixes, so every request computes its whole prompt.
    """
    name = "trtllm"

    def __init__(self, dtype="bfloat16", kv_cache_memory_bytes=None, block_reuse=False,
                 max_seq_len=2048, max_batch_size=256, max_num_tokens=8192, cache_dir=None,
                 logger=None):
        self.dtype, self.kv_cache_memory_bytes, self.block_reuse = dtype, kv_cache_memory_bytes, block_reuse
        self.build = dict(max_seq_len=max_seq_len, max_batch_size=max_batch_size,
                          max_num_tokens=max_num_tokens)
        self.cache_dir, self.logger = cache_dir, logger
        self.llm = None

    def load(self, model_id, device, cache_dir=None):
        from tensorrt_llm import BuildConfig
        from tensorrt_llm._tensorrt_engine import LLM          # the TensorRT engine backend
        from tensorrt_llm.llmapi import KvCacheConfig
        if torch.device(device).index not in (None, 0):
            raise ValueError("TensorRTLLMRuntime runs on the first visible GPU: choose it with "
                             "CUDA_VISIBLE_DEVICES and pass device='cuda:0'")
        ctx = self.logger.measure("trtllm_load", device=device) if self.logger else nullcontext()
        with ctx:
            path = local_weights(model_id, cache_dir)
            kv = KvCacheConfig(enable_block_reuse=self.block_reuse, **(
                {"max_tokens": kv_cache_tokens(path, self.kv_cache_memory_bytes, self.dtype)}
                if self.kv_cache_memory_bytes is not None else {}))
            # one engine per model and build settings, built once
            key = hashlib.sha1(json.dumps([path, self.dtype, self.build]).encode()).hexdigest()[:12]
            engine_dir = os.path.join(self.cache_dir, f"{os.path.basename(model_id.rstrip('/'))}_{key}") \
                if self.cache_dir else None
            if engine_dir and os.path.isfile(os.path.join(engine_dir, "config.json")):
                self.llm = LLM(model=engine_dir, tokenizer=path, kv_cache_config=kv)
            else:
                self.llm = LLM(model=path, dtype=self.dtype, kv_cache_config=kv,
                               build_config=BuildConfig(**self.build))
                if engine_dir:
                    self.llm.save(engine_dir)
            self.rep = repetition_penalty(path)

    def generate(self, prompt_ids, max_new_tokens, pad_token_id=None):
        from tensorrt_llm import SamplingParams
        params = SamplingParams(max_tokens=max_new_tokens, top_k=1, repetition_penalty=self.rep)
        outputs = self.llm.generate([list(i) for i in prompt_ids], params, use_tqdm=False)
        return [list(o.outputs[0].token_ids) for o in outputs]

    def unload(self):
        if self.llm is not None:
            self.llm.shutdown()
        self.llm = None

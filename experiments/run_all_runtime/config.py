import os

# Runtime case study: one FMTK pipeline (DINOv2-S + linear decoder on EuroSAT), run on
# each inference runtime at each precision. Same layout as experiments/run_all/config.py.

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")   # built engines / ONNX files

device = "cuda:0"
repeats = 3          # runs per pipeline, each in its own process; odd repeats go in reverse order

backbones = {
    'dinosmall': {
        'model_type': 'dinov2',
        'model_name': 'small',
    },
}

decoders = {
    'linear_dinosmall_imgclass10': {
        'decoder_type': 'linear',
        'decoder_config': {
            'device': device,
            'cfg': {'input_dim': 384, 'output_dim': 10, 'mode': 'CLS'},   # checkpoint trained on the CLS token
        }
    },
}

datasets = {
    'EuroSAT': {
        'dataset_path': os.path.join(REPO, 'dataset', 'EuroSAT'),
        'dataset_type': 'EuroSAT',
    },
}

# Each runtime at its recommended inference settings, no model-specific changes.
# At fp16 every runtime stores fp16 weights.
runtimes = {
    'pytorch':       {'fp32': None,                                   # FMTK default, no runtime
                      'fp16': {'weights': 'cast'}},
    'torch_compile': {'fp32': {'mode': 'max-autotune-no-cudagraphs', 'weights': 'fp32'},
                      'fp16': {'mode': 'max-autotune-no-cudagraphs', 'weights': 'cast'}},
    'tensorrt':      {'fp32': {'optimization_level': 5, 'cache_dir': os.path.join(CACHE, 'engines')},
                      'fp16': {'optimization_level': 5, 'cache_dir': os.path.join(CACHE, 'engines')}},
    'onnxruntime':   {'fp32': {'optimize': 'vit', 'cache_dir': os.path.join(CACHE, 'onnx')},
                      'fp16': {'optimize': 'vit', 'cache_dir': os.path.join(CACHE, 'onnx')}},
}

path = {'decoder': 'linear_dinosmall_imgclass10', 'path': 'eurosatclass_dinosmall_linear'}

# ── LLM: text-only Qwen2.5 on SST-2, generated with HF generate() or vLLM ──────────
# python main.py <out.csv> llm_sst2   (each runtime runs in its env: runtime_python)
for size in ('0.5b', '1.5b', '3b'):
    backbones[f'qwen2.5-{size}'] = {
        'model_type': 'qwen_text',
        'model_name': f'qwen2.5-{size}',
        'model_config': {'max_new_tokens': 10},
    }

datasets['sst2'] = {'dataset_type': 'sst2', 'max_samples': 500}

# bf16 everywhere, greedy. Every engine gets the same 2 GiB KV cache (vLLM in bytes,
# SGLang and TensorRT-LLM in the tokens that fit in 2 GiB), CUDA graphs on, and reuse
# of shared prompt prefixes off, so every request computes its whole prompt.
KV = 2 * 2**30
generation_runtimes = {
    'hf':     {'dtype': 'bfloat16'},
    'vllm':   {'dtype': 'bfloat16', 'kv_cache_memory_bytes': KV, 'max_model_len': 2048,
               'enforce_eager': False, 'enable_prefix_caching': False},
    # SGLang lowers chunked_prefill_size and cuda_graph_max_bs on GPUs under 20 GB (to 2048 and 8):
    # set as vLLM and TensorRT-LLM have them. It then leaves too little for the weights unless
    # mem_fraction_static is given; the KV cache stays capped at 2 GiB (max_total_tokens).
    'sglang': {'dtype': 'bfloat16', 'kv_cache_memory_bytes': KV, 'context_length': 2048,
               'radix_cache': False, 'chunked_prefill_size': 8192, 'cuda_graph_max_bs': 256,
               'mem_fraction_static': 0.8},
    'trtllm': {'dtype': 'bfloat16', 'kv_cache_memory_bytes': KV, 'max_seq_len': 2048,
               'block_reuse': False, 'cache_dir': os.path.join(CACHE, 'trtllm_engines')},
}

# Each engine pins its own torch, so each runs in its own environment (HF in vLLM's)
ENVS = '/nfs/obelix/users2/hshastri/anaconda3/envs'
runtime_python = {
    'hf':     f'{ENVS}/fmtk-vllm/bin/python',
    'vllm':   f'{ENVS}/fmtk-vllm/bin/python',
    'sglang': f'{ENVS}/fmtk-sglang/bin/python',
    'trtllm': f'{ENVS}/fmtk-trtllm/bin/python',
}
runtime_env = {   # extra environment variables per runtime
    # FlashInfer (SGLang's attention kernels) compiles some kernels on first use: needs ninja and nvcc
    # (CUDA 12.6's nvcc first: /usr/bin/nvcc is CUDA 11.5, too old for its headers)
    'sglang': {'PATH': f"/usr/local/cuda-12.6/bin:{ENVS}/fmtk-sglang/bin:{os.environ.get('PATH', '')}",
               'CUDA_HOME': '/usr/local/cuda-12.6'},
    # TensorRT-LLM loads libpython from the env; one GPU: its worker runs in our process, not via MPI
    'trtllm': {'LD_LIBRARY_PATH': f'{ENVS}/fmtk-trtllm/lib', 'TLLM_WORKER_USE_SINGLE_PROCESS': '1'},
}

tasks = {
    'eurosat_imgclass': {
        'task_type': 'classification',
        'datasets': ['EuroSAT'],
        'pipelines': [
            {'backbone': 'dinosmall', 'runtime': rt, 'precision': prec, 'paths': [path]}
            for prec in ('fp32', 'fp16') for rt in ('pytorch', 'torch_compile', 'tensorrt', 'onnxruntime')
        ],
        'inference_config': {'batch_size': 1, 'shuffle': False},
    },
    # batch 1: one request at a time. 'all': the whole test set in one batch, so vLLM's
    # scheduler batches all 500 requests continuously; HF still generates one at a time.
    'llm_sst2': {
        'task_type': 'sentiment',
        'datasets': ['sst2'],
        'pipelines': [
            {'backbone': f'qwen2.5-{size}', 'runtime': rt, 'batch_size': bs}
            for size in ('0.5b', '1.5b', '3b') for bs in (1, 'all') for rt in ('hf', 'vllm', 'sglang', 'trtllm')
        ],
        'inference_config': {'shuffle': False},
    },
}

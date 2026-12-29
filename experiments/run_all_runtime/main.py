import json
import os
import subprocess
import sys

from config import tasks, repeats, runtime_python, runtime_env

if __name__ == "__main__":
    log_file = sys.argv[1] if len(sys.argv) > 1 else "runtime_metrics.csv"
    only = sys.argv[2:]          # task names to run (default: all); the LLM task needs the fmtk-vllm env
    for task_name, task_info in tasks.items():
        if only and task_name not in only:
            continue
        print(f"\n=== Running task: {task_name} ===")
        pipelines = task_info["pipelines"]

        # Build pass: the first run of a runtime builds and caches its engine; its numbers
        # go to a separate file so build leftovers never reach the results.
        runs = [(p, log_file.replace(".csv", "_builds.csv")) for p in pipelines]
        # Measured runs, each in a fresh process; odd repeats in reverse order
        for r in range(repeats):
            runs += [(p, log_file) for p in (pipelines if r % 2 == 0 else pipelines[::-1])]

        for p, out in runs:
            print(f"--- {p['backbone']} on {p['runtime']} {p.get('precision', '')} "
                  f"batch {p.get('batch_size', task_info['inference_config'].get('batch_size'))} -> {out} ---")
            subprocess.run([runtime_python.get(p["runtime"], sys.executable), "worker.py", json.dumps({
                "task_name": task_name,
                "task_info": task_info,
                "pipeline": p,
                "file_name": out,
            })], env={**os.environ, **runtime_env.get(p["runtime"], {})})

# worker.py
import json
import sys

from inference_pipeline import InferencePipeline

if __name__ == "__main__":
    payload = json.loads(sys.argv[1])
    pipe = InferencePipeline(payload["task_name"], payload["task_info"], payload["pipeline"], payload["file_name"])
    pipe.run()

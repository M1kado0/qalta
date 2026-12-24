"""Write a Kaggle script kernel that carries the qalta package and runs training.

    python scripts/build_kaggle.py --user NAME --name qalta-pilot --data NAME/qalta-shards [--resume-from NAME/kernel]
"""

import argparse
import base64
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SCRIPT = '''import base64, importlib.util, io, os, pathlib, subprocess, sys, tarfile, tempfile
import torch

for module, package in (("av", "av"), ("sentencepiece", "sentencepiece")):
    if importlib.util.find_spec(module) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", package], check=True)

code = tempfile.mkdtemp()
tarfile.open(fileobj=io.BytesIO(base64.b64decode("%(code)s")), mode="r:gz").extractall(code)
inputs = pathlib.Path("/kaggle/input")
data = next(inputs.rglob("index.parquet")).parent
checkpoints = sorted(inputs.rglob("last.pt"))
gpus = torch.cuda.device_count()
assert gpus, "no GPU in this session"
command = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={gpus}",
           "-m", "qalta.train", "--data", str(data), "--out", "/kaggle/working/run", "--hours", "%(hours)s"]
if checkpoints:
    command += ["--resume", str(checkpoints[-1])]
subprocess.run(command, cwd=code, env=dict(os.environ, PYTHONWARNINGS="ignore", OMP_NUM_THREADS="1",
           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"), check=True)
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--data", required=True, help="dataset slug with the shards")
    parser.add_argument("--resume-from", help="kernel slug whose output holds last.pt")
    parser.add_argument("--hours", type=float, default=11.3)
    args = parser.parse_args()

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        tar.add(ROOT / "qalta", arcname="qalta",
                filter=lambda f: None if "__pycache__" in f.name else f)
    out = ROOT / "kaggle" / args.name
    out.mkdir(parents=True, exist_ok=True)
    code = base64.b64encode(buffer.getvalue()).decode()
    (out / "run.py").write_text(SCRIPT % {"code": code, "hours": args.hours})
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{args.user}/{args.name}", "title": args.name, "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [args.data], "competition_sources": [],
        "kernel_sources": [args.resume_from] if args.resume_from else [],
    }, indent=2))
    print(f"{out}: {(out / 'run.py').stat().st_size} bytes")


if __name__ == "__main__":
    main()

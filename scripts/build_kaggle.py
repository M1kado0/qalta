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

SCRIPT = '''import base64, importlib.util, io, os, pathlib, subprocess, sys, tarfile, tempfile, time
import torch

for module, package in (("av", "av"), ("sentencepiece", "sentencepiece"), ("soundfile", "soundfile")):
    if importlib.util.find_spec(module) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", package], check=True)

code = tempfile.mkdtemp()
tarfile.open(fileobj=io.BytesIO(base64.b64decode("%(code)s")), mode="r:gz").extractall(code)
inputs = pathlib.Path("/kaggle/input")
data = next(inputs.rglob("index.parquet")).parent
checkpoints = sorted(inputs.rglob("last.pt"))
assert checkpoints or not %(continues)s, "the attached kernel output has no last.pt"
gpus = torch.cuda.device_count()
assert gpus, "no GPU in this session"
command = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={gpus}",
           "-m", "qalta.train", "--data", str(data), "--out", "/kaggle/working/run"]
environment = dict(os.environ, PYTHONWARNINGS="ignore", OMP_NUM_THREADS="1",
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
command += %(extra)s
saved = "/kaggle/working/run/last.pt"
resume = ["--resume", str(checkpoints[-1])] if checkpoints else []
if %(smoke)s:  # a few steps, then continue from the checkpoint just written
    for run in (command + ["--max-steps", "40"], command + ["--max-steps", "80", "--resume", saved]):
        subprocess.run(run, cwd=code, env=environment, check=True)
else:  # a crash after hours of training restarts from the last checkpoint
    deadline = time.time() + %(hours)s * 3600
    for attempt in range(4):
        left = (deadline - time.time()) / 3600
        run = command + resume + ["--hours", f"{left:.2f}"]
        if subprocess.run(run, cwd=code, env=environment).returncode == 0:
            break
        print("training crashed, restarting from the last checkpoint", flush=True)
        resume = ["--resume", saved] if os.path.exists(saved) else resume
    else:
        raise SystemExit("training failed four times")
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--data", required=True, help="dataset slug with the shards")
    parser.add_argument("--resume-from", help="kernel slug whose output holds last.pt")
    parser.add_argument("--hours", type=float, default=11.0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--extra", default="", help="more arguments for qalta.train")
    args = parser.parse_args()

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        tar.add(ROOT / "qalta", arcname="qalta",
                filter=lambda f: None if "__pycache__" in f.name else f)
    out = ROOT / "kaggle" / args.name
    out.mkdir(parents=True, exist_ok=True)
    code = base64.b64encode(buffer.getvalue()).decode()
    (out / "run.py").write_text(SCRIPT % {"code": code, "hours": args.hours, "smoke": args.smoke, "continues": bool(args.resume_from),
                                 "extra": args.extra.split()})
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{args.user}/{args.name}", "title": args.name, "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [args.data], "competition_sources": [],
        "kernel_sources": [args.resume_from] if args.resume_from else [],
    }, indent=2))
    print(f"{out}: {(out / 'run.py').stat().st_size} bytes")


if __name__ == "__main__":
    main()

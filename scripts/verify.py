"""Run the CPU verification suite and retain machine-readable evidence."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    command = [sys.executable,"-m","pytest","-q", "--junitxml",str(out/"pytest.xml")]
    result = subprocess.run(command,cwd=root,env=env,text=True,capture_output=True)
    (out/"pytest.log").write_text(result.stdout+result.stderr,encoding="utf-8")
    report = {"time_utc":datetime.now(timezone.utc).isoformat(), "python":sys.version,
              "executable":sys.executable,"exit_code":result.returncode,"command":command,
              "versions":{name:importlib.metadata.version(name) for name in ("torch","transformers","httpx","pytest")},
              "references":json.loads((root/"references.lock.json").read_text()),
              "code_sha256":{str(path.relative_to(root)):hashlib.sha256(path.read_bytes()).hexdigest()
                             for folder in ("src", "tests") for path in sorted((root/folder).rglob("*.py"))},
              "robot_episodes_executed":0,"pretrained_model_training_started":False}
    if (out/"pytest.xml").exists():
        suites = ET.parse(out/"pytest.xml").getroot()
        report["tests"] = {name:sum(int(s.get(name,0)) for s in suites) for name in ("tests","failures","errors","skipped")}
    (out/"verification.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(result.stdout, end="")
    if result.stderr:
        print(result.stderr,file=sys.stderr,end="")
    print(f"Verification report: {out/'verification.json'}")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())

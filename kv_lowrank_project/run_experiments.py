"""Run sanity checks and all three CPU experiments with streamed phase logs.

Run from any working directory; relative output paths resolve against this
project root. The manifest is updated before and after each subprocess so an
interrupted or unsuccessful pipeline remains distinguishable from completion.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


PROJECT_ROOT = Path(__file__).resolve().parent


def _utc_now() -> str:
    """Return an explicit UTC ISO-8601 timestamp."""
    return datetime.now(timezone.utc).isoformat()


def _write_manifest(path: Path, manifest: dict) -> None:
    """Replace the manifest atomically after each phase transition."""
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _phase(name: str, command: list[str], log_path: Path, environment: dict[str, str], manifest: dict, manifest_path: Path) -> int:
    """Stream one child process to the console and its log, recording status."""
    record = {
        "name": name, "command": command, "cwd": str(PROJECT_ROOT),
        "log": str(log_path), "started_utc": _utc_now(), "status": "running",
        "finished_utc": None, "duration_seconds": None, "returncode": None,
    }
    manifest["phases"].append(record)
    _write_manifest(manifest_path, manifest)
    print(f"\n[{name}] {shlex.join(command)}", flush=True)
    start = time.perf_counter()
    process: subprocess.Popen[str] | None = None
    returncode = 1
    with log_path.open("w", encoding="utf-8") as log:
        try:
            process = subprocess.Popen(
                command, cwd=PROJECT_ROOT, env=environment,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            returncode = process.wait()
            record["status"] = "completed" if returncode == 0 else "failed"
        except KeyboardInterrupt:
            if process is not None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            returncode = 130
            record["status"] = "interrupted"
            print(f"\n[{name}] Interrupted; remaining phases will not run.", flush=True)
            log.write("\nPipeline interrupted by user.\n")
        except OSError as error:
            returncode = 127
            record["status"] = "failed"
            record["error"] = str(error)
            message = f"[{name}] Cannot start or read subprocess: {error}"
            print(message, file=sys.stderr, flush=True)
            log.write(message + "\n")
            if process is not None and process.poll() is None:
                process.terminate()
                process.wait()
        finally:
            record["finished_utc"] = _utc_now()
            record["duration_seconds"] = time.perf_counter() - start
            record["returncode"] = returncode
            _write_manifest(manifest_path, manifest)
    print(f"[{name}] {record['status']} in {record['duration_seconds']:.2f}s; log: {log_path}", flush=True)
    return returncode


def main() -> int:
    """Parse settings, establish child environments, and execute each phase."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=221)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--text-source", choices=("auto", "fallback", "wikitext"), default="fallback")
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--timing-sequences", type=int, default=1)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--offline", action="store_true", help="Require locally cached pretrained model files for GPT-2 extraction")
    args = parser.parse_args()
    if args.threads < 1 or args.repeats < 1 or args.timing_sequences < 1 or args.warmups < 0:
        parser.error("threads, repeats, and timing-sequences must be positive; warmups must be nonnegative")
    output = Path(args.output_dir)
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    output = output.resolve()
    log_dir = output / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    cache = PROJECT_ROOT / ".mplconfig"
    hf_cache = PROJECT_ROOT / "data" / "hf_cache"
    cache.mkdir(parents=True, exist_ok=True)
    hf_cache.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    overrides = {
        "HF_HOME": str(hf_cache), "MPLCONFIGDIR": str(cache), "XDG_CACHE_HOME": str(cache),
        "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": str(args.threads), "MKL_NUM_THREADS": str(args.threads),
        "OPENBLAS_NUM_THREADS": str(args.threads), "VECLIB_MAXIMUM_THREADS": str(args.threads),
        "NUMEXPR_NUM_THREADS": str(args.threads), "BLIS_NUM_THREADS": str(args.threads),
    }
    environment.update(overrides)
    common_arguments = ["--seed", str(args.seed), "--threads", str(args.threads), "--output-dir", str(output)]
    python = sys.executable
    exp2 = [python, "-m", "src.exp2_gpt2", *common_arguments, "--text-source", args.text_source]
    if args.offline:
        exp2.append("--local-files-only")
    phases = [
        ("01_sanity_before", [python, "-m", "pytest", "-q", "tests/test_sanity.py"]),
        ("02_synthetic", [python, "-m", "src.exp1_synthetic", *common_arguments]),
        ("03_gpt2", exp2),
        ("04_sanity_after_extraction", [python, "-m", "pytest", "-q", "tests/test_sanity.py"]),
        ("05_cost", [python, "-m", "src.exp3_cost", *common_arguments, "--repeats", str(args.repeats), "--warmups", str(args.warmups), "--timing-sequences", str(args.timing_sequences)]),
        ("06_report", [python, "-m", "src.report_results", "--output-dir", str(output)]),
    ]
    manifest = {
        "started_utc": _utc_now(), "finished_utc": None, "duration_seconds": None,
        "status": "running", "python": python, "project_root": str(PROJECT_ROOT),
        "output_dir": str(output), "arguments": vars(args), "environment_overrides": overrides,
        "planned_phases": [name for name, _ in phases], "phases": [],
    }
    manifest_path = output / "pipeline_manifest.json"
    _write_manifest(manifest_path, manifest)
    start = time.perf_counter()
    result = 0
    for name, command in phases:
        result = _phase(name, command, log_dir / f"{name}.log", environment, manifest, manifest_path)
        if result:
            manifest["status"] = "interrupted" if result == 130 else "failed"
            manifest["failed_phase"] = name
            print(f"Pipeline stopped at {name} (exit {result}). See {log_dir / (name + '.log')}", file=sys.stderr, flush=True)
            break
    else:
        manifest["status"] = "completed"
    manifest["finished_utc"] = _utc_now()
    manifest["duration_seconds"] = time.perf_counter() - start
    manifest["returncode"] = result
    _write_manifest(manifest_path, manifest)
    print(f"Pipeline {manifest['status']}; manifest: {manifest_path}", flush=True)
    return result if result >= 0 else 128 - result


if __name__ == "__main__":
    raise SystemExit(main())

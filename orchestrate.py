#!/usr/bin/env python3
"""Coordinate exact-identity isolated or concurrent multi-GPU calibration.

Planning is the default and never starts the CUDA benchmark or nvidia-smi.
Live execution requires both --execute and an exact sorted UUID confirmation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any


SCHEMA_VERSION = "forgekeeper.gddr-multigpu.v1"


@dataclass(frozen=True)
class Device:
    gpu_uuid: str
    pci_bus_id: str
    placement: dict[str, Any]
    control: dict[str, Any]


def _load_manifest(path: pathlib.Path, group_name: str) -> tuple[dict[str, Any], list[Device]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"manifest schema_version must be {SCHEMA_VERSION}")
    by_uuid: dict[str, Device] = {}
    for raw in payload.get("devices", []):
        uuid = str(raw.get("gpu_uuid", ""))
        bdf = str(raw.get("pci_bus_id", ""))
        if not uuid.startswith("GPU-") or not bdf:
            raise ValueError("every device requires exact gpu_uuid and pci_bus_id")
        if uuid in by_uuid:
            raise ValueError(f"duplicate device UUID: {uuid}")
        by_uuid[uuid] = Device(uuid, bdf, dict(raw.get("placement", {})), dict(raw.get("control", {})))
    group = payload.get("groups", {}).get(group_name)
    if not isinstance(group, list) or not group:
        raise ValueError(f"group {group_name!r} is absent or empty")
    if len(set(group)) != len(group):
        raise ValueError("group contains duplicate UUIDs")
    try:
        devices = [by_uuid[str(uuid)] for uuid in group]
    except KeyError as error:
        raise ValueError(f"group references unknown UUID: {error.args[0]}") from error
    return payload, devices


def _confirmation(devices: list[Device]) -> str:
    return ",".join(sorted(device.gpu_uuid for device in devices))


def _file_token(value: str) -> str:
    return "".join(character if character.isalnum() or character in "-_" else "_" for character in value)


def _control_args(control: dict[str, Any]) -> list[str]:
    mapping = {
        "snapshot_path": "--control-snapshot",
        "snapshot_id": "--control-snapshot-id",
        "requested_memory_offset_khz": "--requested-memory-offset-khz",
        "readback_memory_offset_khz": "--readback-memory-offset-khz",
        "physical_mclk_mhz": "--physical-mclk-mhz",
        "effective_gddr_gbps": "--effective-gddr-gbps",
        "requested_xbar_offset_khz": "--requested-xbar-offset-khz",
        "readback_xbar_offset_khz": "--readback-xbar-offset-khz",
        "requested_sys_offset_khz": "--requested-sys-offset-khz",
        "readback_sys_offset_khz": "--readback-sys-offset-khz",
        "requested_video_offset_khz": "--requested-video-offset-khz",
        "readback_video_offset_khz": "--readback-video-offset-khz",
        "requested_nvvdd_uv": "--requested-nvvdd-uv",
        "readback_nvvdd_uv": "--readback-nvvdd-uv",
        "requested_msvdd_uv": "--requested-msvdd-uv",
        "readback_msvdd_uv": "--readback-msvdd-uv",
    }
    result: list[str] = []
    for key, option in mapping.items():
        value = control.get(key)
        if value is not None:
            result.extend([option, str(value)])
    return result


def _command(args: argparse.Namespace, device: Device, result_path: pathlib.Path,
             barrier_dir: pathlib.Path | None, barrier_id: str | None) -> list[str]:
    command = [
        str(args.bench_exe),
        "--device-uuid", device.gpu_uuid,
        "--pci-bus-id", device.pci_bus_id,
        "--allocation-mib", str(args.allocation_mib),
        "--max-allocation-mib", str(args.max_allocation_mib),
        "--vram-fraction-limit", str(args.vram_fraction_limit),
        "--warmups", str(args.warmups),
        "--repetitions", str(args.repetitions),
        "--correctness-epochs", str(args.correctness_epochs),
        "--retention-ms", str(args.retention_ms),
        "--output", str(result_path),
    ]
    if args.quick_correctness:
        command.append("--quick-correctness")
    if args.skip_pcie:
        command.append("--skip-pcie")
    if args.skip_latency:
        command.append("--skip-latency")
    if barrier_dir is not None and barrier_id is not None:
        command.extend([
            "--barrier-directory", str(barrier_dir),
            "--barrier-id", barrier_id,
            "--barrier-timeout-ms", str(args.barrier_timeout_ms),
        ])
    command.extend(_control_args(device.control))
    return command


def _capture_topology(output_dir: pathlib.Path) -> dict[str, Any]:
    executable = shutil.which("nvidia-smi.exe") or shutil.which("nvidia-smi")
    if not executable:
        return {"available": False, "error": "nvidia-smi not found"}
    commands = {
        "matrix": [executable, "topo", "-m"],
        "identity": [executable, "--query-gpu=uuid,pci.bus_id,name", "--format=csv,noheader"],
    }
    receipt: dict[str, Any] = {"available": True, "files": {}}
    for name, command in commands.items():
        completed = subprocess.run(command, check=False, capture_output=True, text=True, timeout=30)
        path = output_dir / f"nvidia-smi-{name}.txt"
        path.write_text(completed.stdout, encoding="utf-8")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        receipt["files"][name] = {
            "path": str(path), "sha256": digest, "exit_code": completed.returncode,
            "stderr": completed.stderr.strip() or None,
        }
        if completed.returncode != 0:
            receipt["available"] = False
    return receipt


def _wait_for_ready(processes: dict[str, subprocess.Popen[str]], barrier_dir: pathlib.Path,
                    barrier_id: str, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    expected = {uuid: barrier_dir / f"{barrier_id}.{uuid}.ready.json" for uuid in processes}
    while time.monotonic() < deadline:
        failed = {uuid: process.poll() for uuid, process in processes.items() if process.poll() is not None}
        if failed:
            raise RuntimeError(f"benchmark exited before concurrency barrier: {failed}")
        if all(path.is_file() for path in expected.values()):
            release_tmp = barrier_dir / f"{barrier_id}.release.tmp"
            release = barrier_dir / f"{barrier_id}.release"
            release_tmp.write_text("release\n", encoding="utf-8")
            release_tmp.replace(release)
            return
        time.sleep(0.025)
    raise TimeoutError("not every physical GPU reached the bounded concurrency barrier")


def _stop_owned_processes(processes: dict[str, subprocess.Popen[str]]) -> None:
    for process in processes.values():
        if process.poll() is None:
            process.terminate()
    deadline = time.monotonic() + 5.0
    for process in processes.values():
        if process.poll() is None:
            try:
                process.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5.0)


def _metric_map(result: dict[str, Any], namespace: str) -> dict[str, float]:
    output: dict[str, float] = {}
    for metric in result.get(namespace, {}).get("metrics", []):
        name = str(metric.get("name") or metric.get("direction") or "")
        if namespace == "device_gddr":
            value = metric.get("median_gbytes_per_s")
        else:
            value = metric.get("median_gbytes_per_s")
        if name and isinstance(value, (int, float)):
            output[name] = float(value)
    return output


def _aggregate_namespace(results: dict[str, dict[str, Any]], namespace: str,
                         straggler_ratio: float) -> dict[str, Any]:
    names = sorted({name for result in results.values() for name in _metric_map(result, namespace)})
    aggregate: dict[str, Any] = {}
    for name in names:
        per_device = {
            uuid: metrics[name]
            for uuid, result in results.items()
            if name in (metrics := _metric_map(result, namespace))
        }
        values = list(per_device.values())
        maximum = max(values)
        relative = {uuid: value / maximum if maximum else 0.0 for uuid, value in per_device.items()}
        aggregate[name] = {
            "per_device_gbytes_per_s": per_device,
            "minimum_gbytes_per_s": min(values),
            "maximum_gbytes_per_s": maximum,
            "mean_gbytes_per_s": statistics.fmean(values),
            "sum_gbytes_per_s": sum(values),
            "coefficient_of_variation": statistics.pstdev(values) / statistics.fmean(values) if len(values) > 1 and statistics.fmean(values) else 0.0,
            "relative_to_fastest": relative,
            "stragglers": sorted(uuid for uuid, ratio in relative.items() if ratio < straggler_ratio),
        }
    return aggregate


def _baseline_comparison(current: dict[str, Any], baseline_path: pathlib.Path | None,
                         contention_ratio: float) -> dict[str, Any] | None:
    if baseline_path is None:
        return None
    baseline_bytes = baseline_path.read_bytes()
    baseline = json.loads(baseline_bytes)
    comparison: dict[str, Any] = {
        "baseline_path": str(baseline_path),
        "baseline_sha256": hashlib.sha256(baseline_bytes).hexdigest(),
        "contention_ratio": contention_ratio,
        "namespaces": {},
    }
    for namespace in ("device_gddr", "host_pcie"):
        current_namespace = current.get(namespace, {})
        baseline_namespace = baseline.get("aggregate", {}).get(namespace, {})
        metrics: dict[str, Any] = {}
        for name, current_metric in current_namespace.items():
            baseline_metric = baseline_namespace.get(name, {})
            ratios: dict[str, float] = {}
            for uuid, value in current_metric.get("per_device_gbytes_per_s", {}).items():
                baseline_value = baseline_metric.get("per_device_gbytes_per_s", {}).get(uuid)
                if isinstance(baseline_value, (int, float)) and baseline_value:
                    ratios[uuid] = float(value) / float(baseline_value)
            metrics[name] = {
                "concurrent_to_isolated_ratio": ratios,
                "contention_degradation_candidates": sorted(
                    uuid for uuid, ratio in ratios.items() if ratio < contention_ratio
                ),
            }
        comparison["namespaces"][namespace] = metrics
    return comparison


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-exe", type=pathlib.Path, required=True)
    parser.add_argument("--device-manifest", type=pathlib.Path, required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--mode", choices=("isolated", "concurrent"), default="isolated")
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--allocation-mib", type=int, default=512)
    parser.add_argument("--max-allocation-mib", type=int, default=2048)
    parser.add_argument("--vram-fraction-limit", type=float, default=0.70)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repetitions", type=int, default=7)
    parser.add_argument("--correctness-epochs", type=int, default=2)
    parser.add_argument("--retention-ms", type=int, default=0)
    parser.add_argument("--quick-correctness", action="store_true")
    parser.add_argument("--skip-pcie", action="store_true")
    parser.add_argument("--skip-latency", action="store_true")
    parser.add_argument("--barrier-timeout-ms", type=int, default=120_000)
    parser.add_argument("--process-timeout-s", type=float, default=3600.0)
    parser.add_argument("--straggler-ratio", type=float, default=0.90)
    parser.add_argument("--baseline-group-result", type=pathlib.Path)
    parser.add_argument("--contention-ratio", type=float, default=0.90)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--confirm-group", default="")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if not 0.0 < args.straggler_ratio <= 1.0:
        raise ValueError("--straggler-ratio must be in (0, 1]")
    if not 0.0 < args.contention_ratio <= 1.0:
        raise ValueError("--contention-ratio must be in (0, 1]")
    manifest, devices = _load_manifest(args.device_manifest, args.group)
    confirmation = _confirmation(devices)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    barrier_id = _file_token(f"{args.group}-{int(time.time() * 1000)}") if args.mode == "concurrent" else None
    barrier_dir = args.output_dir / "barrier" if barrier_id else None
    commands = {
        device.gpu_uuid: _command(
            args, device, args.output_dir / f"{device.gpu_uuid}.json", barrier_dir, barrier_id
        )
        for device in devices
    }
    plan = {
        "schema_version": SCHEMA_VERSION,
        "status": "planned" if not args.execute else "executing",
        "gpu_execution": bool(args.execute),
        "mode": args.mode,
        "group": args.group,
        "required_confirmation": confirmation,
        "devices": [
            {"gpu_uuid": device.gpu_uuid, "pci_bus_id": device.pci_bus_id, "placement": device.placement}
            for device in devices
        ],
        "topology_from_manifest": manifest.get("topology"),
        "commands": commands,
        "metric_namespace_rule": "host_pcie and device_gddr remain separate",
    }
    plan_path = args.output_dir / "multigpu-plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return 0
    if args.confirm_group != confirmation:
        raise ValueError(f"--confirm-group must exactly equal {confirmation}")
    if not args.bench_exe.is_file():
        raise FileNotFoundError(args.bench_exe)

    topology_receipt = _capture_topology(args.output_dir)
    stderr_paths: dict[str, str] = {}
    exit_codes: dict[str, int] = {}
    if args.mode == "isolated":
        for device in devices:
            completed = subprocess.run(
                commands[device.gpu_uuid], check=False, capture_output=True, text=True,
                timeout=args.process_timeout_s,
            )
            stderr_path = args.output_dir / f"{device.gpu_uuid}.stderr.txt"
            stderr_path.write_text(completed.stderr, encoding="utf-8")
            stderr_paths[device.gpu_uuid] = str(stderr_path)
            exit_codes[device.gpu_uuid] = completed.returncode
    else:
        assert barrier_dir is not None and barrier_id is not None
        barrier_dir.mkdir(parents=True, exist_ok=True)
        processes = {
            device.gpu_uuid: subprocess.Popen(
                commands[device.gpu_uuid], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
            for device in devices
        }
        try:
            _wait_for_ready(processes, barrier_dir, barrier_id, args.barrier_timeout_ms / 1000.0)
            for uuid, process in processes.items():
                stdout, stderr = process.communicate(timeout=args.process_timeout_s)
                stdout_path = args.output_dir / f"{uuid}.stdout.txt"
                stderr_path = args.output_dir / f"{uuid}.stderr.txt"
                stdout_path.write_text(stdout, encoding="utf-8")
                stderr_path.write_text(stderr, encoding="utf-8")
                stderr_paths[uuid] = str(stderr_path)
                exit_codes[uuid] = int(process.returncode)
        except BaseException:
            _stop_owned_processes(processes)
            raise

    results: dict[str, dict[str, Any]] = {}
    for device in devices:
        result_path = args.output_dir / f"{device.gpu_uuid}.json"
        if result_path.is_file():
            results[device.gpu_uuid] = json.loads(result_path.read_text(encoding="utf-8"))
    device_aggregate = _aggregate_namespace(results, "device_gddr", args.straggler_ratio) if results else {}
    pcie_aggregate = _aggregate_namespace(results, "host_pcie", args.straggler_ratio) if results else {}
    current_aggregate = {"device_gddr": device_aggregate, "host_pcie": pcie_aggregate}
    baseline_comparison = _baseline_comparison(current_aggregate, args.baseline_group_result, args.contention_ratio)
    device_stragglers = sorted({
        uuid for metric in device_aggregate.values() for uuid in metric.get("stragglers", [])
    })
    transfer_bottlenecks = sorted({
        uuid for metric in pcie_aggregate.values() for uuid in metric.get("stragglers", [])
    })
    accepted = (
        len(results) == len(devices)
        and all(code == 0 for code in exit_codes.values())
        and all(result.get("status") == "accepted" for result in results.values())
    )
    receipt = {
        "schema_version": SCHEMA_VERSION,
        "status": "accepted" if accepted else "failed",
        "mode": args.mode,
        "group": args.group,
        "exact_placement": plan["devices"],
        "topology_from_manifest": manifest.get("topology"),
        "live_topology_receipt": topology_receipt,
        "exit_codes": exit_codes,
        "stderr_paths": stderr_paths,
        "per_device_result_paths": {
            device.gpu_uuid: str(args.output_dir / f"{device.gpu_uuid}.json") for device in devices
        },
        "aggregate": {
            "device_gddr": device_aggregate,
            "host_pcie": pcie_aggregate,
            "namespaces_combined": False,
            "straggler_ratio": args.straggler_ratio,
            "heterogeneous_device_stragglers": device_stragglers,
            "peer_relative_transfer_bottleneck_candidates": transfer_bottlenecks,
            "concurrent_vs_isolated": baseline_comparison,
        },
    }
    receipt_path = args.output_dir / "multigpu-result.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0 if accepted else 3


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"forgegpu_gddr_orchestrate: {error}", file=sys.stderr)
        raise SystemExit(2)

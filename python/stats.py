#!/usr/bin/env python3
"""Reproduce the image-cipher tests and measurements reported in the article."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any

os.environ.setdefault("OPENCV_LOG_LEVEL", "OFF")

import cv2
import numpy as np
import scipy
from scipy.stats import chisquare, norm
from tabulate import tabulate


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CIPHER = ROOT / "cuda" / "bin" / "cipher.out"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results" / "article_suite"
DEFAULT_IMAGES = (
    "repositorio/set1/montage.tif",
    "repositorio/set3/lena3.tif",
    "repositorio/set3/monarch.tif",
    "repositorio/set3/peppers3.tif",
)
DEFAULT_SEED = 20261129
KEY_SEGMENTS = (
    "CA/column state",
    "block permutation",
    "CML seeds",
    "map parameters",
    "steganographic key",
)


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def required_raw_key_layout(
    image: np.ndarray,
    block_size: int,
) -> tuple[int, int, list[tuple[str, int, int]]]:
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    rows, width = image.shape[:2]
    channels = int(image.shape[2]) if image.ndim == 3 else 1
    unstacked_width = width * channels if channels == 3 else width
    side = math.ceil(math.sqrt(rows * unstacked_width + 5))
    side = ((side + block_size - 1) // block_size) * block_size
    cml_blocks = (side + 62) // 63
    byte_lengths = (
        side * 2,
        4,
        (side + cml_blocks - 1) * 4,
        (side + cml_blocks) * 4,
        8,
    )
    layout: list[tuple[str, int, int]] = []
    start = 0
    for label, byte_length in zip(KEY_SEGMENTS, byte_lengths):
        end = start + byte_length * 8
        layout.append((label, start, end))
        start = end
    return side, start, layout


def derive_raw_key(label: str, bit_length: int, seed: int) -> str:
    material = hashlib.shake_256(f"{seed}:{label}:raw-test-key".encode()).digest(
        (bit_length + 7) // 8
    )
    return "".join(f"{byte:08b}" for byte in material)[:bit_length]


def flip_segment_bits(
    key: str,
    layout: list[tuple[str, int, int]],
    flips_per_segment: int,
) -> list[tuple[str, int, str]]:
    variants: list[tuple[str, int, str]] = []
    for label, start, end in layout:
        if label in {"CML seeds", "map parameters"}:
            data_start = start + (32 if label == "CML seeds" else 0)
            words = max(1, (end - data_start) // 32)
            indices = np.unique(
                np.linspace(0, words - 1, num=min(flips_per_segment, words), dtype=int)
            )
            positions = [data_start + int(word) * 32 + 24 for word in indices]
        elif label == "block permutation":
            positions = [
                start + offset
                for offset in (24, 25, 26, 27, 28)[:flips_per_segment]
                if start + offset < end
            ]
        else:
            offsets = np.unique(
                np.linspace(0, end - start - 1, num=min(flips_per_segment, end - start), dtype=int)
            )
            positions = [start + int(offset) for offset in offsets]
        for position in positions:
            flipped = "1" if key[position] == "0" else "0"
            variants.append((label, position, key[:position] + flipped + key[position + 1 :]))
    return variants


class CipherRunner:
    def __init__(
        self,
        executable: Path,
        password: str,
        rounds: int,
        block_size: int,
        transition: int,
        binary_key: bool,
    ) -> None:
        self.executable = str(executable)
        self.password = password
        self.rounds = str(rounds)
        self.block_size = str(block_size)
        self.transition = str(transition)
        self.binary_key = binary_key
        self.recovery_hex: str | None = None

    def run(
        self,
        image: np.ndarray,
        *,
        encrypt: bool,
        password: str | None = None,
        binary_key: bool | None = None,
    ) -> tuple[np.ndarray, float | None]:
        success, encoded = cv2.imencode(".png", image)
        if not success:
            raise ValueError("Could not encode input image as PNG")
        use_binary_key = self.binary_key if binary_key is None else binary_key
        command = [
            self.executable,
            "STDIN",
            "STDOUT",
            self.password if password is None else password,
            self.rounds,
            "1" if encrypt else "0",
            self.block_size,
            self.transition,
            "0",
            "1" if use_binary_key else "0",
        ]
        if not encrypt and self.recovery_hex:
            command.append(self.recovery_hex)
        try:
            result = subprocess.run(
                command,
                input=encoded.tobytes(),
                capture_output=True,
                check=True,
                timeout=120,
            )
        except subprocess.CalledProcessError as exc:
            message = exc.stderr.decode("utf-8", errors="ignore")
            raise RuntimeError(f"CUDA cipher failed: {message}") from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("CUDA cipher timed out after 120 seconds") from exc
        if not result.stdout:
            raise ValueError("CUDA cipher returned empty output")

        stderr = result.stderr.decode("utf-8", errors="ignore")
        time_match = re.search(r"EXEC_TIME:\s*([0-9.eE+-]+)", stderr)
        recovery_matches = re.findall(r"Recovery hex:\s*([0-9a-fA-F]+)", stderr)
        if encrypt and recovery_matches:
            self.recovery_hex = recovery_matches[-1]
        decoded = cv2.imdecode(np.frombuffer(result.stdout, np.uint8), cv2.IMREAD_UNCHANGED)
        if decoded is None:
            raise RuntimeError("CUDA cipher returned an unreadable image")
        return decoded, float(time_match.group(1)) if time_match else None


def calculate_global_entropy(image: np.ndarray) -> float:
    values = np.asarray(image, dtype=np.uint8).reshape(-1)
    if values.size == 0:
        raise ValueError("Cannot calculate entropy for an empty image")
    counts = np.bincount(values, minlength=256).astype(np.float64)
    probabilities = counts[counts > 0] / values.size
    return float(-np.sum(probabilities * np.log2(probabilities)))


def calculate_chi_square(image: np.ndarray) -> dict[str, float]:
    values = np.asarray(image, dtype=np.uint8).reshape(-1)
    if values.size == 0:
        raise ValueError("Cannot calculate chi-square for an empty image")
    statistic, p_value = chisquare(np.bincount(values, minlength=256))
    return {"statistic": float(statistic), "p_value": float(p_value)}


def _correlation(left: np.ndarray, right: np.ndarray) -> float:
    left = left.astype(np.float64) - np.mean(left)
    right = right.astype(np.float64) - np.mean(right)
    denominator = np.sqrt(np.sum(left**2) * np.sum(right**2))
    return float(np.sum(left * right) / denominator) if denominator else 0.0


def calculate_correlations(image: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(image, dtype=np.uint8)
    if values.ndim == 3:
        values = cv2.cvtColor(values, cv2.COLOR_BGR2GRAY)
    if values.ndim != 2 or values.size == 0:
        raise ValueError("Expected a non-empty 2D or 3D image")
    pairs = (
        (values[:, :-1], values[:, 1:]),
        (values[:-1, :], values[1:, :]),
        (values[:-1, :-1], values[1:, 1:]),
    )
    return tuple(_correlation(a.reshape(-1), b.reshape(-1)) for a, b in pairs)


def calculate_npcr_uaci(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    first = np.asarray(first, dtype=np.int16)
    second = np.asarray(second, dtype=np.int16)
    if first.shape != second.shape:
        raise ValueError("Images must have the same shape")
    if first.size == 0:
        raise ValueError("Cannot compare empty images")
    difference = np.abs(first - second)
    return (
        float(np.count_nonzero(difference) / difference.size * 100),
        float(np.mean(difference) / 255 * 100),
    )


def differential_critical_values(sample_size: int) -> dict[str, float]:
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    z = float(norm.ppf(0.975))
    levels = 256.0
    npcr_mean = 255.0 / levels
    npcr_margin = z * np.sqrt(255.0 / (levels**2 * sample_size))
    uaci_mean = (levels + 2.0) / (3.0 * levels)
    uaci_variance = (levels**2 - 1.0) * (levels + 2.0) / (18.0 * levels**2)
    uaci_margin = z * np.sqrt(uaci_variance / sample_size)
    return {
        "npcr_lower": float((npcr_mean - npcr_margin) * 100),
        "uaci_lower": float((uaci_mean - uaci_margin) * 100),
        "uaci_upper": float((uaci_mean + uaci_margin) * 100),
    }


def run_statistical_benchmark(
    original: np.ndarray,
    encrypted: np.ndarray,
    decrypted: np.ndarray,
) -> dict[str, Any]:
    corr_h, corr_v, corr_d = calculate_correlations(encrypted)
    return {
        "round_trip": {"exact_match": bool(np.array_equal(original, decrypted))},
        "ciphertext": {
            "entropy": calculate_global_entropy(encrypted),
            "chi2_p_value": calculate_chi_square(encrypted)["p_value"],
            "corr_h": corr_h,
            "corr_v": corr_v,
            "corr_d": corr_d,
        },
    }


def _differential_tests(
    runner: CipherRunner,
    original: np.ndarray,
    baseline: np.ndarray,
    trials: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    npcr_values, uaci_values = [], []
    for _ in range(trials):
        changed = original.copy()
        flat = changed.reshape(-1)
        index = int(rng.integers(0, flat.size))
        flat[index] = np.uint8((int(flat[index]) + 1) % 256)
        encrypted, _ = runner.run(changed, encrypt=True)
        npcr, uaci = calculate_npcr_uaci(baseline, encrypted)
        npcr_values.append(npcr)
        uaci_values.append(uaci)

    critical = differential_critical_values(baseline.size)
    npcr = np.asarray(npcr_values)
    uaci = np.asarray(uaci_values)
    return {
        "trials": trials,
        "perturbation": "+1 mod 256 at random scalar entry",
        "npcr_mean": float(np.mean(npcr)),
        "npcr_sd": float(np.std(npcr, ddof=1)) if trials > 1 else 0.0,
        "uaci_mean": float(np.mean(uaci)),
        "uaci_sd": float(np.std(uaci, ddof=1)) if trials > 1 else 0.0,
        "critical_95": critical,
        "npcr_pass_95_count": int(np.sum(npcr >= critical["npcr_lower"])),
        "uaci_pass_95_count": int(
            np.sum((uaci >= critical["uaci_lower"]) & (uaci <= critical["uaci_upper"]))
        ),
    }


def _key_sensitivity(
    runner: CipherRunner,
    original: np.ndarray,
    baseline: np.ndarray,
    key: str,
    layout: list[tuple[str, int, int]],
    flips_per_segment: int,
) -> dict[str, Any]:
    results: dict[str, list[float]] = {}
    for segment, _, changed_key in flip_segment_bits(key, layout, flips_per_segment):
        encrypted, _ = runner.run(
            original,
            encrypt=True,
            password=changed_key,
            binary_key=True,
        )
        npcr, _ = calculate_npcr_uaci(baseline, encrypted)
        results.setdefault(segment, []).append(npcr)
    return {
        "segment_summary": {
            segment: {
                "trials": len(values),
                "mean_npcr": float(np.mean(values)),
                "all_changed": bool(all(value > 0 for value in values)),
            }
            for segment, values in results.items()
        }
    }


def _image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Image not found or unreadable: {path}")
    if image.dtype != np.uint8 or image.ndim not in (2, 3):
        raise ValueError(f"Expected an 8-bit grayscale or color image: {path}")
    if image.ndim == 3 and image.shape[2] != 3:
        raise ValueError(f"Only grayscale and 3-channel images are supported: {path}")
    return image


def _command_output(command: list[str], cwd: Path = ROOT) -> str | None:
    try:
        result = subprocess.run(
            command, cwd=cwd, capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 and result.stdout.strip() else None


def _environment() -> dict[str, Any]:
    gpu = _command_output(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    )
    cuda = _command_output(["nvcc", "--version"])
    release = next((line.strip() for line in (cuda or "").splitlines() if "release" in line.lower()), None)
    return {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "opencv_version": cv2.__version__,
        "cpu": platform.processor() or None,
        "gpu": gpu,
        "cuda_toolkit": release,
        "git_commit": _command_output(["git", "rev-parse", "HEAD"]),
    }


def run_article_campaign(
    image_paths: list[Path],
    executable: Path,
    *,
    rounds: int = 3,
    block_size: int = 8,
    transition: int = 10,
    warmups: int = 3,
    repeats: int = 10,
    diff_trials: int = 100,
    key_flips: int = 5,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    if not image_paths:
        raise ValueError("At least one image is required")
    if warmups < 0 or repeats < 1 or diff_trials < 1 or key_flips < 1:
        raise ValueError("Warmups must be non-negative; repeats and test counts must be positive")

    reports = []
    for index, path in enumerate(image_paths, start=1):
        print(f"\n[{index}/{len(image_paths)}] Article evaluation: {path.name}", flush=True)
        original = _image(path)
        side, key_bits, layout = required_raw_key_layout(original, block_size)
        key_seed = seed + index * 1009
        key = derive_raw_key(f"{path.name}:{original.shape[0]}x{original.shape[1]}", key_bits, key_seed)
        runner = CipherRunner(executable, key, rounds, block_size, transition, binary_key=True)

        encrypted, _ = runner.run(original, encrypt=True)
        decrypted, _ = runner.run(encrypted, encrypt=False)
        statistics = run_statistical_benchmark(original, encrypted, decrypted)
        if not statistics["round_trip"]["exact_match"]:
            raise RuntimeError(f"Exact round-trip failed for {path.name}")

        differential = _differential_tests(
            runner, original, encrypted, diff_trials, key_seed + 7
        )
        sensitivity = _key_sensitivity(
            runner, original, encrypted, key, layout, key_flips
        )

        timing_key = hashlib.sha256(
            f"stats-benchmark:{seed}:{sha256_file(path)}:{original.shape[0]}x{original.shape[1]}".encode()
        ).hexdigest()
        timing_runner = CipherRunner(
            executable, timing_key, rounds, block_size, transition, binary_key=False
        )
        for _ in range(warmups):
            warm_cipher, _ = timing_runner.run(original, encrypt=True)
            warm_plain, _ = timing_runner.run(warm_cipher, encrypt=False)
            if not np.array_equal(original, warm_plain):
                raise RuntimeError(f"Timing warm-up round-trip failed for {path.name}")

        encrypt_times, decrypt_times = [], []
        for _ in range(repeats):
            timed_cipher, encrypt_seconds = timing_runner.run(original, encrypt=True)
            timed_plain, decrypt_seconds = timing_runner.run(timed_cipher, encrypt=False)
            if encrypt_seconds is None or decrypt_seconds is None:
                raise RuntimeError("Cipher output did not contain EXEC_TIME")
            if not np.array_equal(original, timed_plain):
                raise RuntimeError(f"Timing round-trip failed for {path.name}")
            encrypt_times.append(encrypt_seconds * 1000)
            decrypt_times.append(decrypt_seconds * 1000)

        print(
            f"   H={statistics['ciphertext']['entropy']:.5f}; "
            f"NPCR={differential['npcr_mean']:.4f}%; "
            f"UACI={differential['uaci_mean']:.4f}%",
            flush=True,
        )
        reports.append(
            {
                "image": path.name,
                "category": path.parent.name,
                "image_path": str(path),
                "image_sha256": sha256_file(path),
                "width": int(original.shape[1]),
                "height": int(original.shape[0]),
                "channels": int(original.shape[2]) if original.ndim == 3 else 1,
                "padded_side": side,
                "statistical": statistics,
                "differential": differential,
                "key_sensitivity": sensitivity,
                "performance_1x": {
                    "encrypt_internal": {"median_ms": float(median(encrypt_times))},
                    "decrypt_internal": {"median_ms": float(median(decrypt_times))},
                },
            }
        )

    return {
        "schema_version": "2.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "build": {
            "executable": str(executable),
            "executable_sha256": sha256_file(executable),
            "precision": "unknown",
        },
        "environment": _environment(),
        "parameters": {
            "rounds": rounds,
            "block_size": block_size,
            "transition_length": transition,
            "warmups": warmups,
            "timing_repeats": repeats,
            "differential_trials": diff_trials,
            "key_flips_per_segment": key_flips,
            "seed": seed,
        },
        "validity_notes": [
            "Exact pixel-by-pixel recovery is required for every image and timing pair.",
            "Ciphertext metrics use the serialized padded raster.",
            "Statistical and differential tests are empirical, not proofs of security.",
        ],
        "images": reports,
    }


def _image_label(item: dict[str, Any]) -> str:
    stem = Path(item["image"]).stem.capitalize()
    return {
        "Lena1": "Lena (256)",
        "Lena2": "Lena (512)",
        "Lena3": "Lena (RGB)",
        "Peppers2": "Peppers (512)",
        "Peppers3": "Peppers (RGB)",
    }.get(stem, stem)


def generate_latex_tables(campaign: dict[str, Any]) -> str:
    lines = [
        "% Auto-generated by python/stats.py",
        f"% Timestamp UTC: {campaign['timestamp_utc']}",
        f"% Executable SHA-256: {campaign['build']['executable_sha256']}",
        "",
        "% TABLE 1: Ciphertext statistics and execution times",
    ]
    for item in campaign["images"]:
        stats = item["statistical"]
        cipher = stats["ciphertext"]
        timing = item["performance_1x"]
        channels = "RGB" if item["channels"] == 3 else "gray"
        dimensions = f"${item['width']}\\times {item['height']}$ ({channels})"
        lines.append(
            f"{_image_label(item):15s} & {dimensions} & "
            f"{'Yes' if stats['round_trip']['exact_match'] else 'No'} & "
            f"{cipher['entropy']:.5f} & {cipher['corr_h']:+.5f} & "
            f"{cipher['corr_v']:+.5f} & {cipher['corr_d']:+.5f} & "
            f"{cipher['chi2_p_value']:.5f} & "
            f"{timing['encrypt_internal']['median_ms']:.3f} & "
            f"{timing['decrypt_internal']['median_ms']:.3f} \\\\"
        )

    lines.extend(["", "% TABLE 2: Plaintext differential tests (alpha=0.05)"])
    for item in campaign["images"]:
        result = item["differential"]
        critical = result["critical_95"]
        lines.append(
            f"{_image_label(item):15s} & "
            f"${result['npcr_mean']:.4f}\\pm {result['npcr_sd']:.4f}$ & "
            f"{critical['npcr_lower']:.4f} & "
            f"{result['npcr_pass_95_count']}/{result['trials']} & "
            f"${result['uaci_mean']:.4f}\\pm {result['uaci_sd']:.4f}$ & "
            f"[{critical['uaci_lower']:.4f}, {critical['uaci_upper']:.4f}] & "
            f"{result['uaci_pass_95_count']}/{result['trials']} \\\\"
        )

    lines.extend(["", "% TABLE 3: One-bit key sensitivity by segment (mean NPCR %)"])
    for item in campaign["images"]:
        summary = item["key_sensitivity"]["segment_summary"]
        values = [summary.get(name, {}).get("mean_npcr", 0.0) for name in KEY_SEGMENTS]
        lines.append(f"{_image_label(item):15s} & " + " & ".join(f"{v:.4f}" for v in values) + " \\\\")
    return "\n".join(lines) + "\n"


def write_article_campaign_results(
    campaign: dict[str, Any],
    output_dir: Path | str,
) -> dict[str, Path]:
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    slug = Path(campaign["images"][0]["image"]).stem if len(campaign["images"]) == 1 else "corpus"
    prefix = f"article_suite_{slug}_{stamp}"
    artifacts: dict[str, Path] = {}

    json_path = output / f"{prefix}.json"
    json_path.write_text(json.dumps(campaign, indent=2), encoding="utf-8")
    artifacts["json"] = json_path

    summary_path = output / f"{prefix}_summary.csv"
    fields = [
        "image", "category", "width", "height", "channels", "exact_match",
        "cipher_entropy", "cipher_corr_h", "cipher_corr_v", "cipher_corr_d",
        "chi2_p_value", "npcr_mean", "npcr_sd", "npcr_95_lower", "npcr_pass_95",
        "uaci_mean", "uaci_sd", "uaci_95_lower", "uaci_95_upper", "uaci_pass_95",
        "enc_internal_median_ms", "dec_internal_median_ms",
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in campaign["images"]:
            stats = item["statistical"]
            cipher = stats["ciphertext"]
            diff = item["differential"]
            timing = item["performance_1x"]
            writer.writerow(
                {
                    "image": item["image"], "category": item["category"],
                    "width": item["width"], "height": item["height"],
                    "channels": item["channels"],
                    "exact_match": stats["round_trip"]["exact_match"],
                    "cipher_entropy": cipher["entropy"],
                    "cipher_corr_h": cipher["corr_h"], "cipher_corr_v": cipher["corr_v"],
                    "cipher_corr_d": cipher["corr_d"], "chi2_p_value": cipher["chi2_p_value"],
                    "npcr_mean": diff["npcr_mean"], "npcr_sd": diff["npcr_sd"],
                    "npcr_95_lower": diff["critical_95"]["npcr_lower"],
                    "npcr_pass_95": f"{diff['npcr_pass_95_count']}/{diff['trials']}",
                    "uaci_mean": diff["uaci_mean"], "uaci_sd": diff["uaci_sd"],
                    "uaci_95_lower": diff["critical_95"]["uaci_lower"],
                    "uaci_95_upper": diff["critical_95"]["uaci_upper"],
                    "uaci_pass_95": f"{diff['uaci_pass_95_count']}/{diff['trials']}",
                    "enc_internal_median_ms": timing["encrypt_internal"]["median_ms"],
                    "dec_internal_median_ms": timing["decrypt_internal"]["median_ms"],
                }
            )
    artifacts["summary_csv"] = summary_path

    key_path = output / f"{prefix}_key_sensitivity.csv"
    with key_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["image", "segment", "trials", "mean_npcr", "all_changed"]
        )
        writer.writeheader()
        for item in campaign["images"]:
            for segment, result in item["key_sensitivity"]["segment_summary"].items():
                writer.writerow(
                    {
                        "image": item["image"], "segment": segment,
                        "trials": result["trials"], "mean_npcr": result["mean_npcr"],
                        "all_changed": result["all_changed"],
                    }
                )
    artifacts["key_sensitivity_csv"] = key_path

    latex_path = output / f"{prefix}_tables.tex"
    latex_path.write_text(generate_latex_tables(campaign), encoding="utf-8")
    artifacts["latex"] = latex_path
    print("\n[+] Article evaluation artifacts:")
    for name, path in artifacts.items():
        print(f"    - {name:<20s}: {path}")
    return artifacts


def _positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def _nonnegative_int(value: str) -> int:
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("must be zero or a positive integer")
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reproduce the article's core image-cipher evaluation."
    )
    parser.add_argument("--images", nargs="+", type=Path, help="images (default: four article images)")
    parser.add_argument("--exe", type=Path, default=DEFAULT_CIPHER, help="CUDA executable")
    parser.add_argument("--rounds", type=_positive_int, default=3)
    parser.add_argument("--block-size", type=_positive_int, default=8)
    parser.add_argument("--trans", type=_positive_int, default=10)
    parser.add_argument("--warmups", type=_nonnegative_int, default=3)
    parser.add_argument("--repeats", type=_positive_int, default=10)
    parser.add_argument("--diff-trials", type=_positive_int, default=100)
    parser.add_argument("--key-flips", type=_positive_int, default=5)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser


def _resolve_images(parser: argparse.ArgumentParser, requested: list[Path] | None) -> list[Path]:
    images = [Path(path) for path in DEFAULT_IMAGES] if requested is None else requested
    resolved = []
    for image in images:
        path = image.expanduser()
        if not path.is_file():
            path = ROOT / path
        if not path.is_file():
            parser.error(f"image not found: {image}")
        resolved.append(path.resolve())
    return resolved


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    executable = args.exe.expanduser().resolve()
    if not executable.is_file():
        parser.error(f"CUDA executable not found: {executable}")
    images = _resolve_images(parser, args.images)
    campaign = run_article_campaign(
        images,
        executable,
        rounds=args.rounds,
        block_size=args.block_size,
        transition=args.trans,
        warmups=args.warmups,
        repeats=args.repeats,
        diff_trials=args.diff_trials,
        key_flips=args.key_flips,
        seed=args.seed,
    )

    rows = []
    for item in campaign["images"]:
        stats = item["statistical"]
        diff = item["differential"]
        timing = item["performance_1x"]
        rows.append(
            [
                item["image"], "yes" if stats["round_trip"]["exact_match"] else "NO",
                f"{stats['ciphertext']['entropy']:.5f}",
                f"{stats['ciphertext']['chi2_p_value']:.5f}",
                f"{diff['npcr_mean']:.4f}", f"{diff['uaci_mean']:.4f}",
                f"{timing['encrypt_internal']['median_ms']:.3f}",
                f"{timing['decrypt_internal']['median_ms']:.3f}",
            ]
        )
    print("\n=== Article evaluation ===")
    print(
        tabulate(
            rows,
            headers=["Image", "Exact", "Entropy", "Chi-square p", "NPCR %", "UACI %", "Enc. ms", "Dec. ms"],
            tablefmt="github",
        )
    )
    write_article_campaign_results(campaign, args.output_dir)


if __name__ == "__main__":
    main()

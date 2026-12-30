#!/usr/bin/env python3
"""phoonnx の CPU 実行可否をローカル情報だけで確認する検証スクリプト。

外部通信・モデルダウンロードは行わない。
使い方:
  python scripts/verify_phoonnx.py
  PHOONNX_MODEL=/path/to/model.onnx python scripts/verify_phoonnx.py
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import os
import platform
import shutil
import tempfile
import time
import tracemalloc
from pathlib import Path

TARGET_PACKAGE = "phoonnx"
TARGET_VERSION = "未指定(要固定)"


def _pkg_info() -> dict:
    info = {"installed": False, "version": None, "license": "未確認", "files": []}
    try:
        dist = importlib.metadata.distribution(TARGET_PACKAGE)
        info["installed"] = True
        info["version"] = dist.version
        meta = dist.metadata
        info["license"] = meta.get("License-Expression") or meta.get("License") or "未確認"
        info["files"] = [str(p) for p in (dist.files or [])[:5]]
    except importlib.metadata.PackageNotFoundError:
        pass
    return info


def _find_local_model(explicit: str | None) -> Path | None:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    env = os.environ.get("PHOONNX_MODEL")
    if env:
        candidates.append(Path(env))
    for base in [Path.cwd() / "models", Path.cwd() / ".cache"]:
        if base.exists():
            candidates.extend(base.glob("*.onnx"))
    for c in candidates:
        if c.is_file():
            return c
    return None


def _try_generate(model_path: Path | None) -> dict:
    result = {
        "attempted": False,
        "ok": False,
        "output": None,
        "seconds": None,
        "peak_mb": None,
        "reason": "未確認",
    }
    if model_path is None:
        result["reason"] = "ローカルONNXモデルが未確認のため生成は未実施(外部通信なし)"
        return result
    try:
        mod = importlib.import_module(TARGET_PACKAGE)
    except Exception as e:
        result["reason"] = f"phoonnx未導入のため生成不可: {e.__class__.__name__}"
        return result

    result["attempted"] = True
    out = Path(tempfile.gettempdir()) / "phoonnx_verify.wav"
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        # API差異に備え、代表的な呼び出しを順に試す
        if hasattr(mod, "TTS"):
            tts = mod.TTS(str(model_path))
            audio = tts.synthesize("テストです。")
            if hasattr(audio, "save"):
                audio.save(str(out))
            elif isinstance(audio, (bytes, bytearray)):
                out.write_bytes(audio)
            else:
                # numpy array等の場合はwaveで保存を試みる
                import wave

                data = getattr(audio, "tobytes", lambda: bytes(audio))()
                sr = int(getattr(tts, "sample_rate", 22050))
                with wave.open(str(out), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(sr)
                    wf.writeframes(data)
        else:
            raise RuntimeError("既知のTTS APIが見つからない")
        elapsed = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        result.update(
            ok=out.exists() and out.stat().st_size > 0,
            output=str(out),
            seconds=round(elapsed, 3),
            peak_mb=round(peak / (1024 * 1024), 2),
            reason="生成成功" if out.exists() and out.stat().st_size > 0 else "生成物が空",
        )
    except Exception as e:
        elapsed = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        result.update(
            ok=False,
            output=str(out) if out.exists() else None,
            seconds=round(elapsed, 3),
            peak_mb=round(peak / (1024 * 1024), 2),
            reason=f"生成失敗: {e.__class__.__name__}: {e}",
        )
    finally:
        tracemalloc.stop()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="phoonnx CPU実行可否のローカル検証")
    parser.add_argument("--model", help="ローカルONNXモデルのパス(任意)")
    args = parser.parse_args()

    pkg = _pkg_info()
    model = _find_local_model(args.model)
    gen = _try_generate(model)

    checks = {
        "対象": f"{TARGET_PACKAGE} (TigreGotico/phoonnx, OSS基盤)",
        "固定版導入可否": (
            f"導入済み version={pkg['version']}" if pkg["installed"] else "未確認(未導入)。固定版は未検証"
        ),
        "コード利用条件(ライセンス)": (
            f"パッケージメタデータ: {pkg['license']} / 出典報告: Apache-2.0 (要確認)"
            if pkg["installed"]
            else "未確認(未導入)。出典報告: Apache-2.0 (要確認)"
        ),
        "音声素材/モデルの利用条件": "未確認(モデル未同梱・モデルごとのライセンス要確認)",
        "CPU/メモリで短音声生成": (
            f"{'可' if gen['ok'] else '不可/未確認'} ({gen['reason']})"
            + (f" time={gen['seconds']}s peak={gen['peak_mb']}MB out={gen['output']}" if gen["attempted"] else "")
        ),
        "外部通信": "なし(このスクリプトはダウンロード/通信を行わない)",
        "実行環境": f"python={platform.python_version()} platform={platform.platform()} cpu={platform.machine()}",
    }

    print("== phoonnx ローカル検証結果 ==")
    for k, v in checks.items():
        print(f"- {k}: {v}")
    if not pkg["installed"]:
        print("- 補足: pip等での導入は未実施。固定版を決めるには別途ローカルで要確認。")
    if model is None:
        print("- 補足: モデル未指定/未検出。PHOONNX_MODEL か --model でローカルモデルを指定すると生成確認を試行。")
    return 0 if (pkg["installed"] or not gen["attempted"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())

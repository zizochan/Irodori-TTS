"""scripts/tests 共通のヘルパー。

upstream の tests/support.py には依存しない(upstream の更新で壊れないようにするため)。
"""

from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"

# scripts/ 配下のスクリプトと irodori_tts パッケージを import できるようにする。
for _path in (REPO_ROOT, SCRIPTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


def write_sine_wav(
    path: Path,
    *,
    seconds: float,
    sample_rate: int = 16000,
    channels: int = 1,
    frequency: float = 440.0,
) -> Path:
    """合成したサイン波を wav として書き出す(テスト用の音声。実在の音声は使わない)。"""
    num_samples = max(1, int(round(seconds * sample_rate)))
    t = np.arange(num_samples, dtype=np.float32) / float(sample_rate)
    mono = 0.3 * np.sin(2.0 * math.pi * frequency * t).astype(np.float32)
    data = mono if channels == 1 else np.stack([mono] * channels, axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), data, sample_rate)
    return path


class FakeCodec:
    """DACVAECodec の代わりに使う軽量な偽物。

    モデルをダウンロードせずに encode_reference() の前後処理を検証するためのもの。
    hop_length サンプルごとに 1 フレームの latent を返す。
    """

    def __init__(self, *, latent_dim: int = 32, hop_length: int = 160) -> None:
        self.latent_dim = latent_dim
        self.hop_length = hop_length
        self.calls: list[dict[str, Any]] = []

    def encode_waveform(
        self,
        waveform: torch.Tensor,
        sample_rate: int,
        *,
        normalize_db: float | None = None,
        ensure_max: bool | None = None,
    ) -> torch.Tensor:
        self.calls.append(
            {
                "shape": tuple(waveform.shape),
                "sample_rate": sample_rate,
                "normalize_db": normalize_db,
                "ensure_max": ensure_max,
            }
        )
        frames = int(waveform.shape[-1]) // self.hop_length
        return torch.ones(1, frames, self.latent_dim)


def import_script(name: str) -> ModuleType:
    """scripts/ 配下のスクリプトをモジュールとして import する。"""
    return importlib.import_module(name)

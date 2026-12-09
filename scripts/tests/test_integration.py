"""実際の DACVAE コーデックを使う結合テスト。

コーデックのダウンロードと実行に時間がかかるため、既定ではスキップする。
実行するには環境変数 RUN_SCRIPTS_INTEGRATION=1 を指定する:

    RUN_SCRIPTS_INTEGRATION=1 uv run --no-sync python -m unittest discover -s scripts/tests
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import torch
from scripts_test_support import import_script, write_sine_wav

from irodori_tts.codec import DACVAECodec
from irodori_tts.inference_runtime import default_runtime_device
from irodori_tts.reference import load_reference_latents

encode_ref_latent = import_script("encode_ref_latent")

RUN_INTEGRATION = os.environ.get("RUN_SCRIPTS_INTEGRATION") == "1"


@unittest.skipUnless(RUN_INTEGRATION, "set RUN_SCRIPTS_INTEGRATION=1 to run")
class RealCodecTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.codec = DACVAECodec.load(device=default_runtime_device(), normalize_db=-16.0)

    def test_encoded_latent_round_trips_through_inference_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_name:
            tmp = Path(tmp_name)
            wav = write_sine_wav(tmp / "ref.wav", seconds=2.0, sample_rate=24000)

            latent = encode_ref_latent.encode_reference(self.codec, wav, normalize_db=-16.0)
            self.assertEqual(latent.ndim, 3)
            self.assertEqual(latent.shape[0], 1)
            self.assertEqual(latent.shape[2], self.codec.latent_dim)
            self.assertGreater(latent.shape[1], 0)
            self.assertTrue(torch.isfinite(latent).all())

            output = tmp / "ref.pt"
            torch.save(latent, output)
            loaded, _ = load_reference_latents(
                [str(output)],
                latent_dim=self.codec.latent_dim,
                max_frames=None,
                dtype=torch.float32,
            )
            self.assertEqual(tuple(loaded.shape), tuple(latent.shape))


if __name__ == "__main__":
    unittest.main()

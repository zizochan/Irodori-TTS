"""scripts/encode_ref_latent.py のテスト(モデルのダウンロード不要)。"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from scripts_test_support import FakeCodec, import_script, write_sine_wav

from irodori_tts.codec import DACVAECodec
from irodori_tts.reference import encode_reference_wavs, load_reference_latents

encode_ref_latent = import_script("encode_ref_latent")


class UpstreamApiTests(unittest.TestCase):
    """スクリプトが依存している upstream の API が変わっていないかを検査する。

    他のテストでは DACVAECodec を偽物に差し替えるため、引数名の変更はここで検出する。
    """

    def test_codec_load_accepts_the_arguments_the_scripts_pass(self) -> None:
        params = inspect.signature(DACVAECodec.load).parameters
        for name in ("repo_id", "device", "normalize_db"):
            self.assertIn(name, params)

    def test_codec_encode_waveform_accepts_the_arguments_the_scripts_pass(self) -> None:
        params = inspect.signature(DACVAECodec.encode_waveform).parameters
        for name in ("waveform", "sample_rate", "normalize_db", "ensure_max"):
            self.assertIn(name, params)

    def test_encode_reference_wavs_accepts_the_arguments_the_scripts_pass(self) -> None:
        params = inspect.signature(encode_reference_wavs).parameters
        for name in ("normalize_db", "ensure_max", "max_ref_seconds", "max_frames"):
            self.assertIn(name, params)

    def test_default_codec_repo_matches_upstream(self) -> None:
        parser = argparse.ArgumentParser()
        encode_ref_latent.add_encode_options(parser)
        upstream_default = inspect.signature(DACVAECodec.load).parameters["repo_id"].default
        self.assertEqual(parser.parse_args([]).codec_repo, upstream_default)


class ParseOptionalFloatTests(unittest.TestCase):
    def test_disable_keywords_return_none(self) -> None:
        for raw in ("none", "NULL", " off ", "disable", "Disabled"):
            with self.subTest(raw=raw):
                self.assertIsNone(encode_ref_latent.parse_optional_float(raw))

    def test_numbers_are_parsed(self) -> None:
        self.assertEqual(encode_ref_latent.parse_optional_float("-16"), -16.0)
        self.assertEqual(encode_ref_latent.parse_optional_float("3.5"), 3.5)

    def test_invalid_values_are_rejected(self) -> None:
        for raw in ("abc", "nan", "inf", ""):
            with self.subTest(raw=raw), self.assertRaises(argparse.ArgumentTypeError):
                encode_ref_latent.parse_optional_float(raw)


class EncodeOptionsTests(unittest.TestCase):
    def _parse(self, *argv: str) -> argparse.Namespace:
        parser = argparse.ArgumentParser()
        encode_ref_latent.add_encode_options(parser)
        return parser.parse_args(list(argv))

    def test_defaults(self) -> None:
        args = self._parse()
        self.assertIsNone(args.device)
        self.assertEqual(args.normalize_db, -16.0)
        self.assertTrue(args.ensure_max)
        self.assertIsNone(args.max_ref_seconds)

    def test_overrides(self) -> None:
        args = self._parse(
            "--device", "cpu",
            "--normalize-db", "none",
            "--no-ensure-max",
            "--max-ref-seconds", "12.5",
        )  # fmt: skip
        self.assertEqual(args.device, "cpu")
        self.assertIsNone(args.normalize_db)
        self.assertFalse(args.ensure_max)
        self.assertEqual(args.max_ref_seconds, 12.5)


class EncodeReferenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_returns_cpu_latent_and_passes_options_to_codec(self) -> None:
        wav = write_sine_wav(self.tmp / "ref.wav", seconds=1.0, sample_rate=16000)
        codec = FakeCodec(hop_length=160)

        latent = encode_ref_latent.encode_reference(
            codec, wav, normalize_db=-20.0, ensure_max=False
        )

        self.assertEqual(tuple(latent.shape), (1, 100, 32))
        self.assertEqual(latent.device.type, "cpu")
        (call,) = codec.calls
        self.assertEqual(call["shape"], (1, 1, 16000))  # (1, C, T)
        self.assertEqual(call["sample_rate"], 16000)
        self.assertEqual(call["normalize_db"], -20.0)
        self.assertIs(call["ensure_max"], False)

    def test_stereo_audio_keeps_channel_axis(self) -> None:
        wav = write_sine_wav(self.tmp / "stereo.wav", seconds=0.5, channels=2)
        codec = FakeCodec()

        encode_ref_latent.encode_reference(codec, wav, normalize_db=None)

        self.assertEqual(codec.calls[0]["shape"], (1, 2, 8000))

    def test_max_ref_seconds_trims_long_audio(self) -> None:
        wav = write_sine_wav(self.tmp / "long.wav", seconds=3.0, sample_rate=16000)
        codec = FakeCodec()
        logs: list[str] = []

        encode_ref_latent.encode_reference(
            codec, wav, normalize_db=None, max_ref_seconds=1.5, log=logs.append
        )

        self.assertEqual(codec.calls[0]["shape"][-1], 24000)
        self.assertEqual(len(logs), 1)
        self.assertIn("trimming", logs[0].lower())

    def test_short_audio_and_disabled_limit_are_not_trimmed(self) -> None:
        wav = write_sine_wav(self.tmp / "short.wav", seconds=1.0, sample_rate=16000)
        for max_ref_seconds in (None, 0.0, -1.0, 5.0):
            with self.subTest(max_ref_seconds=max_ref_seconds):
                codec = FakeCodec()
                logs: list[str] = []
                encode_ref_latent.encode_reference(
                    codec,
                    wav,
                    normalize_db=None,
                    max_ref_seconds=max_ref_seconds,
                    log=logs.append,
                )
                self.assertEqual(codec.calls[0]["shape"][-1], 16000)
                self.assertEqual(logs, [])

    def test_empty_latent_raises(self) -> None:
        wav = write_sine_wav(self.tmp / "tiny.wav", seconds=0.001, sample_rate=16000)
        codec = FakeCodec(hop_length=10_000)  # 16 サンプルでは 1 フレームにも満たない

        with self.assertRaises(ValueError):
            encode_ref_latent.encode_reference(codec, wav, normalize_db=None)


class MainTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_main(self, *argv: str) -> tuple[mock.MagicMock, str]:
        stdout = io.StringIO()
        with (
            mock.patch.object(sys, "argv", ["encode_ref_latent.py", *argv]),
            mock.patch.object(
                encode_ref_latent.DACVAECodec, "load", return_value=FakeCodec()
            ) as load,
            contextlib.redirect_stdout(stdout),
        ):
            encode_ref_latent.main()
        return load, stdout.getvalue()

    def test_saves_latent_that_inference_can_read(self) -> None:
        wav = write_sine_wav(self.tmp / "ref.wav", seconds=1.0)
        output = self.tmp / "nested" / "dir" / "ref.pt"

        load, _ = self._run_main(
            "--ref-wav", str(wav), "--output", str(output), "--device", "cpu",
            "--normalize-db", "-18",
        )  # fmt: skip

        load.assert_called_once_with(
            repo_id="Aratako/Semantic-DACVAE-Japanese-32dim", device="cpu", normalize_db=-18.0
        )
        self.assertTrue(output.exists())
        # infer.py --ref-latent と同じ読み込み経路で読めることを確認する。
        latent, _ = load_reference_latents(
            [str(output)], latent_dim=32, max_frames=None, dtype=torch.float32
        )
        self.assertEqual(tuple(latent.shape), (1, 100, 32))

    def test_missing_reference_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            self._run_main(
                "--ref-wav", str(self.tmp / "missing.wav"), "--output", str(self.tmp / "o.pt")
            )


if __name__ == "__main__":
    unittest.main()

"""scripts/batch_encode_ref_latents.py のテスト(モデルのダウンロード不要)。"""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from scripts_test_support import FakeCodec, import_script, write_sine_wav

batch_encode_ref_latents = import_script("batch_encode_ref_latents")


class FindAudioFilesTests(unittest.TestCase):
    def test_picks_mp3_and_wav_case_insensitively_in_sorted_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_name:
            tmp = Path(tmp_name)
            for name in ("b.wav", "a.MP3", "c.WAV", "note.txt", "d.flac"):
                (tmp / name).write_bytes(b"")
            (tmp / "sub.wav").mkdir()  # 拡張子が一致してもディレクトリは対象外

            found = batch_encode_ref_latents.find_audio_files(tmp)

            self.assertEqual([p.name for p in found], ["a.MP3", "b.wav", "c.WAV"])


class SplitDuplicateStemsTests(unittest.TestCase):
    def test_first_file_wins_and_the_rest_are_duplicates(self) -> None:
        files = [Path("a.mp3"), Path("a.wav"), Path("b.wav"), Path("a.WAV")]

        unique, duplicates = batch_encode_ref_latents.split_duplicate_stems(files)

        self.assertEqual(unique, [Path("a.mp3"), Path("b.wav")])
        self.assertEqual(duplicates, [Path("a.wav"), Path("a.WAV")])


class BatchMainTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.input_dir = self.tmp / "voices"
        self.input_dir.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_main(self, *argv: str, expect_exit_code: int = 0) -> tuple[mock.MagicMock, str]:
        stdout = io.StringIO()
        exit_code = 0
        with (
            mock.patch.object(sys, "argv", ["batch_encode_ref_latents.py", *argv]),
            mock.patch.object(
                batch_encode_ref_latents.DACVAECodec, "load", return_value=FakeCodec()
            ) as load,
            contextlib.redirect_stdout(stdout),
        ):
            try:
                batch_encode_ref_latents.main()
            except SystemExit as exc:
                exit_code = exc.code
        self.assertEqual(exit_code, expect_exit_code, stdout.getvalue())
        return load, stdout.getvalue()

    def test_default_output_dir_and_codec_loaded_once(self) -> None:
        write_sine_wav(self.input_dir / "a.wav", seconds=0.5)
        write_sine_wav(self.input_dir / "b.wav", seconds=1.0)

        load, out = self._run_main(str(self.input_dir), "--device", "cpu")

        load.assert_called_once()
        latents_dir = self.input_dir / "latents"
        self.assertEqual(sorted(p.name for p in latents_dir.iterdir()), ["a.pt", "b.pt"])
        self.assertEqual(tuple(torch.load(latents_dir / "b.pt").shape), (1, 100, 32))
        self.assertIn("成功: 2", out)

    def test_existing_outputs_are_skipped_unless_overwrite(self) -> None:
        write_sine_wav(self.input_dir / "a.wav", seconds=0.5)
        out_dir = self.tmp / "out"
        out_dir.mkdir()
        sentinel = torch.zeros(1, 1, 32)
        torch.save(sentinel, out_dir / "a.pt")

        _, out = self._run_main(
            str(self.input_dir), "--output-dir", str(out_dir), "--device", "cpu"
        )
        self.assertIn("スキップ（既存）: 1", out)
        self.assertTrue(torch.equal(torch.load(out_dir / "a.pt"), sentinel))

        _, out = self._run_main(
            str(self.input_dir), "--output-dir", str(out_dir), "--device", "cpu", "--overwrite"
        )
        self.assertIn("成功: 1", out)
        self.assertEqual(tuple(torch.load(out_dir / "a.pt").shape), (1, 50, 32))

    def test_one_broken_file_does_not_stop_the_batch(self) -> None:
        (self.input_dir / "broken.wav").write_bytes(b"this is not audio")
        write_sine_wav(self.input_dir / "ok.wav", seconds=0.5)

        _, out = self._run_main(str(self.input_dir), "--device", "cpu", expect_exit_code=1)

        latents_dir = self.input_dir / "latents"
        self.assertEqual([p.name for p in latents_dir.iterdir()], ["ok.pt"])
        self.assertIn("成功: 1", out)
        self.assertIn("失敗: 1", out)
        self.assertIn("broken.wav", out)

    def test_files_with_the_same_output_name_are_reported(self) -> None:
        write_sine_wav(self.input_dir / "voice.wav", seconds=0.5)
        (self.input_dir / "voice.mp3").write_bytes(b"")  # sorted で先に来るのは voice.mp3

        _, out = self._run_main(str(self.input_dir), "--device", "cpu", expect_exit_code=1)

        # voice.mp3 は空ファイルなので変換に失敗し、voice.wav は重複として変換されない。
        self.assertFalse((self.input_dir / "latents" / "voice.pt").exists())
        self.assertIn("voice.wav", out)
        self.assertIn("重なる", out)
        self.assertIn("失敗: 2", out)

    def test_folder_without_audio_does_not_load_codec(self) -> None:
        (self.input_dir / "readme.txt").write_text("no audio here")

        load, out = self._run_main(str(self.input_dir))

        load.assert_not_called()
        self.assertFalse((self.input_dir / "latents").exists())
        self.assertIn("見つかりませんでした", out)

    def test_missing_input_dir_raises(self) -> None:
        with self.assertRaises(NotADirectoryError):
            self._run_main(str(self.tmp / "missing"))


if __name__ == "__main__":
    unittest.main()

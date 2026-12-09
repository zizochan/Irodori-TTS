# scripts/

このフォークで独自に追加したスクリプトとそのテストです。upstream（fork 元）のファイルとは独立させています。

## スクリプト

| ファイル | 役割 |
|---|---|
| `encode_ref_latent.py` | reference audio（wav / mp3 など）1 ファイルを、`infer.py --ref-latent` / `--ref-latents` で使える `.pt` に変換する |
| `batch_encode_ref_latents.py` | フォルダ内の mp3 / wav をまとめて `.pt` に変換する。コーデックは 1 回だけロードして使い回す。変換処理は `encode_ref_latent.encode_reference()` を共有する。出力名が重なるファイル（`voice.wav` と `voice.mp3` など）は先頭の 1 つだけ変換する。失敗が 1 件でもあれば終了コード 1 で終わる |

```sh
# 1 ファイル
uv run --no-sync python scripts/encode_ref_latent.py \
    --ref-wav path/to/reference.wav --output refs/my_voice.pt

# フォルダ単位（出力先を省略すると <入力フォルダ>/latents/ に保存）
uv run --no-sync python scripts/batch_encode_ref_latents.py path/to/ref_voices

# 生成した latent で推論
uv run --no-sync python infer.py --hf-checkpoint <model> --text "..." \
    --ref-latent refs/my_voice.pt
```

出力される `.pt` は形状 `(1, T_latent, latent_dim)` の CPU テンソルです。
コーデック（既定: `Aratako/Semantic-DACVAE-Japanese-32dim`）の latent なので、同じコーデックを使うモデルであればバージョンを問わず使えます。

### upstream への依存

スクリプトが使っている upstream の API は次のとおりです。upstream の更新でこれらが変わると、スクリプトが動かなくなります。

- `irodori_tts.codec.DACVAECodec.load(repo_id=..., device=..., normalize_db=...)`
- `irodori_tts.reference.encode_reference_wavs(codec, paths, normalize_db=..., ensure_max=..., max_ref_seconds=..., max_frames=...)`
  - `infer.py --ref-wav` が内部で使う関数です。前処理とエンコードをこれに任せることで、`--ref-wav` と同じ latent になるようにしています
- `irodori_tts.devices.default_runtime_device()`
- 推論側の読み込み: `irodori_tts.reference.load_reference_latents()`（テストで互換性を確認）

## テスト

テストは `scripts/tests/` にあります。upstream の `tests/` や `tests/support.py` には依存しないため、upstream のテスト構成が変わっても影響を受けません。

```sh
# 通常のテスト（モデルのダウンロード不要、数秒で終わる）
uv run --no-sync python -m unittest discover -s scripts/tests

# 実際のコーデックを使う結合テストも含める（初回はコーデックのダウンロードが発生する）
RUN_SCRIPTS_INTEGRATION=1 uv run --no-sync python -m unittest discover -s scripts/tests
```

いずれもリポジトリのルートで実行します。

| ファイル | 内容 |
|---|---|
| `test_encode_ref_latent.py` | 依存している upstream API の引数名、オプション解析、`encode_reference()` の切り詰めやエラー処理、`.pt` が推論側の読み込み関数で読めるか |
| `test_batch_encode_ref_latents.py` | 対象ファイルの選び方、出力名の重複検出、出力先の既定値、既存ファイルのスキップ / `--overwrite`、1 件失敗しても続行するか、終了コード |
| `test_integration.py` | 実際のコーデックでエンコードし、推論側で読み込めるか（`RUN_SCRIPTS_INTEGRATION=1` のときだけ実行） |
| `scripts_test_support.py` | テスト用の合成音声（サイン波）の生成と、コーデックの代わりに使う `FakeCodec` |

通常のテストではコーデックを `FakeCodec` に差し替えています。そのため upstream の API の引数名が変わった場合は、`UpstreamApiTests` で検出するようにしています。テスト用の音声はすべてその場で合成しており、実在の音声ファイルは使っていません。

## フォーマッタ / リンタ

upstream と同じ [ruff](https://docs.astral.sh/ruff/) の設定を使います。`scripts/ruff.toml` がルートの `pyproject.toml` の設定を引き継ぎ、`sys.path` を書き換えてから import する作りのため E402 だけを除外しています。

```sh
uvx ruff check --fix scripts
uvx ruff format scripts
```

対象は `scripts/` に限定します。upstream のファイルは整形しません（取り込み時の差分や衝突を避けるため）。

## upstream を取り込んだあとの確認手順

1. `uv sync` で依存関係を更新する（Python のバージョンが上がっている場合は `.python-version` も合わせる）
2. 通常のテストを実行する
3. 結合テスト（`RUN_SCRIPTS_INTEGRATION=1`）を実行する
4. テストが失敗した場合は、上の「upstream への依存」に挙げた API の移動や名前変更を疑う

## スクリプトを変更するときのルール

- 変更したらテストを実行して、すべて通ることを確認する
- 変更したら `uvx ruff check --fix scripts` と `uvx ruff format scripts` を実行し、警告が残っていないことを確認する
- 挙動を変えた場合や機能を追加した場合は、対応するテストも追加・更新する
- upstream のファイルは変更しない（取り込み時の衝突を避けるため）。必要な処理はこのフォルダ内に置く

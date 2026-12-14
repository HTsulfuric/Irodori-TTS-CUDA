# Irodori-TTS-CUDA

**短い録音をもとに、その人の声で日本語の文章を読み上げます。** [Irodori-TTS v5 Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) の通常版（RF）を手元のPCで動かす非公式の音声合成エンジンです。

- **声を選ぶ**　話者本人の同意を得た録音を1本、または[同じ人の録音を複数本](docs/WORKER.md#参照音声)指定できます。
- **会話アプリに組み込む**　[常駐ワーカー](docs/WORKER.md)に一文ずつ送ると、同じ声で順番に読み上げます。RTX 3070では、短い一文目を送ってから音声が届き始めるまでの[中央値は156 ms](docs/WORKER.md#待ち時間の目安)でした。
- **オフラインで使う**　初回に必要なモデルを自動取得します。準備後は[オフラインで合成](docs/MODELS.md#オフラインで使う)できます。録音や読み上げる文章は外部に送信しません。

## 一文を読み上げる

Linux（WSL2を含む）と NVIDIA GPU（Ampere以降）が対象です。実機で確認したのは **WSL2 と RTX 3070（8 GiB）** です。[セットアップ手順](docs/SETUP.md)に沿って Rust と CUDA 関連ライブラリを用意し、[モデルの利用条件](docs/MODELS.md)を確認してください。

リポジトリの直下に `speaker.wav`（48 kHz、モノラル、16/24ビット整数PCM、0.4〜10秒）を用意し、次を実行します。

```bash
cargo build --release --locked
./target/release/irodori-cuda --models models speaker.wav '今日は早かったね。' reply.pcm
ffplay -nodisp -autoexit -f s16le -ar 48000 -ac 1 reply.pcm
```

最後の行で FFmpeg 付属の `ffplay` を使って再生します。もう一度合成するときは出力ファイル名を変えてください。[WAVで保存する方法](docs/SETUP.md#音声をwavで保存する)もあります。

## 公式版との違い

| 機能・環境 | [公式版（v5 Small RF）](https://github.com/Aratako/Irodori-TTS/tree/671c62b078acc6477662488d12da8e5814029e45#features) | Irodori-TTS-CUDA v0.1.0 |
|---|---|---|
| 声の選び方 | 録音か文章で指定、またはおまかせ | 録音で指定。ワーカー起動中は同じ話者 |
| 感情・話し方 | 文章やタグで指定 | 指定不可。読み上げる本文のみ |
| 読み上げ時間 | 自動・秒数・倍率 | 自動・秒数 |
| 1回の生成上限 | 60秒 | 20秒。長文は分けて送信 |
| 直前の音声からの続き生成 | 音声と原稿を指定 | 一文ごとに独立して生成 |
| 操作・アプリ連携 | コマンド・Web画面・Python API | コマンド・常駐ワーカー・[Rust API](src/lib.rs) |
| コマンドの出力 | WAV | 48 kHz モノラルの生PCM |
| Python・PyTorch | 必要 | 初回のモデル取得から不要 |

[公式の推論ガイド](https://github.com/Aratako/Irodori-TTS/blob/671c62b078acc6477662488d12da8e5814029e45/docs/inference.md)も参照してください。本版はRF 40ステップで合成し、各文に電子透かしを入れます。同じ条件でも公式版と波形が異なることがあります。

[セットアップ](docs/SETUP.md) ・ [モデルと利用条件](docs/MODELS.md) ・ [アプリ連携](docs/WORKER.md) ・ [開発者向け資料](docs/DEVELOPMENT.md) ・ [MITライセンス](LICENSE) ・ [第三者の著作権表示](THIRD_PARTY.md)

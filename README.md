# Irodori-TTS-CUDA

[Irodori-TTS v5 Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) の通常版（RF）で、日本語の一文を音声にする非公式の Rust / CUDA 推論エンジンです。常駐ワーカーは話者を起動時に固定し、入力文と発話長を毎回変えられます。1人分の録音を複数指定できます。

- RF 40ステップ、BF16入力・FP32積算を基本に、DACVAEで復号し、SilentCipherで `IRDTS` を埋め込みます。出力は48 kHz、モノラル、符号付きPCM16LEです。
- ビルド、初回のモデル取得・変換、合成までPython、PyTorch、LibTorch、HF CLIは不要です。公式Rustクライアントの [hf-hub](https://docs.rs/hf-hub/1.0.0/hf_hub/) でHugging Faceの共通キャッシュを再利用します。モデルの重みと参照音声は同梱していません。
- RTX 3070の適合環境で専用カーネルを自動選択します。共通経路はSM80以降を対象とし、実機で確認したGPUはRTX 3070です。

[モデルの準備と利用条件](docs/MODELS.md) ・ [ワーカーの通信仕様](docs/WORKER.md) ・ [GPU別の開発・検証](docs/DEVELOPMENT.md)

## 動作環境

Linux x86-64を対象とし、WSL2とRTX 3070 8 GiBで確認しています。Windowsネイティブ、他のGPUでの動作は未確認です。

| 役割 | 確認した構成 |
|---|---|
| ホスト側のビルド | [Rust 1.100.1](rust-toolchain.toml)、Cargo、C++17対応ホストコンパイラ |
| GPU側のビルド | CUDA Toolkit 13.2の `nvcc` と `ptxas`。同梱PTXはISA 9.2 |
| 実行時 | NVIDIAドライバ610.88、cuBLAS・cuBLASLt 12.8.4.1、cuDNN 9.10.2.21とそれらの依存ライブラリ |
| 初回変換のみ | 対応GPU、モデル用に約6.4 GiBと一時領域。未取得の入力にはHTTPS接続とシステムのCA証明書が必要 |

rustupを使う場合、プロジェクト内では `rust-toolchain.toml` の指定でRust 1.100.1に切り替わります。通常のビルドは同梱のPTXを使います。

CUDA Toolkitのコンパイラと実行時のcuBLASは別に指定できます。ライブラリの開発用リンクと実行時の共有ライブラリを用意してください。CUDA Toolkit 13付属のcuBLAS 13だけを使うと、3070の専用設定とは一致しません。

## 一文を合成する

[各モデルの利用条件](docs/MODELS.md)を確認してください。初回は指定ディレクトリとHubキャッシュを調べ、不足分だけを取得して推論用パックを自動作成します。以下はリポジトリのルートからBashで実行します。`REF` には使用の許可を得た、48 kHz・モノラルのPCM16またはPCM24 WAV（0.4〜10秒）を指定します。

```bash
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="$CUDA_HOME/bin:$PATH"
# NVIDIAのライブラリが標準の検索先にない場合のみ実行
# source tools/cuda-libs.sh /path/to/cublas/lib /path/to/cudnn/lib /path/to/other/libs
cargo build --release --locked

BIN=./target/release/irodori-cuda
MODELS=models
REF=/path/to/speaker.wav

"$BIN" --models "$MODELS" "$REF" '今日は早かったね。' 39101 reply.pcm
ffplay -nodisp -autoexit -f s16le -ar 48000 -ac 1 reply.pcm
```

事前に `"$BIN" prepare "$MODELS"` を実行すれば、合成時は変換済みのモデルを再利用します。接続を禁止する場合は `--offline` を付けます。[個別のダウンロードとオフライン変換](docs/MODELS.md)も可能です。

`ffplay` は再生用です。出力はWAVヘッダーを含みません。既存ファイルには上書きしません。seedを省略すると毎回生成します。既定では文章と話者から長さを予測します。固定長を試すには先頭のオプションに `--seconds 1.92` を指定してください。

NVIDIAのライブラリをシステム側に用意している場合は、リンク時に `libcuda.so`、`libcublas.so`、`libcublasLt.so`、`libcudnn.so` が見つかり、実行時にも対応する共有ライブラリを解決できれば `source` を省けます。使用するGPUはCUDAから見える先頭の1枚です。必要なら起動前に `CUDA_VISIBLE_DEVICES` を指定します。

## 常駐ワーカー

```bash
printf '%s\n' '{"id":1,"text":"うん。","seed":42}' \
              '{"id":2,"text":"今日は早かったね。","seed":39101}' |
  "$BIN" --worker --models "$MODELS" "$REF" > replies.bin
```

標準入力は1行1リクエストです。標準出力は各文のバイト数（4バイト、little endian）とPCMの繰り返しです。`replies.bin` の各ヘッダーを外して再生してください。[読み取り例](docs/WORKER.md)があります。標準エラーに起動情報、各発話の長さや経路、計時をJSONで出力します。一文の透かし処理まで完了した後に送信を始めます。

常駐時の待ち時間を短くしたい場合は、VRAMに余裕があれば `KEEP_MIB=3072` を付けて起動します。RTX 3070の対話計測で使用した設定です。LLMと同じGPUを使う場合は、まず未指定で試してください。[メモリ保持の設定とVRAM不足時の応答](docs/WORKER.md#診断とメモリ)を確認できます。

## 対応範囲と既知の差

- 通常版v5 Small RFの平文と固定話者の参照に対応します。MF版、タグやスタイル指定、学習、文中ストリーミングは対象外です。
- 正規化前の本文はUTF-8で4,096バイトまで、トークンは先頭記号込みで2〜128個。自動長は13〜500フレーム（25 Hz）。上限を超える場合は文を分けてください。固定秒数は0より大きく20以下で、0.5秒未満は0.5秒にします。終端の無音判定により実際の出力が短くなる場合があります。
- 同じseedでも公式PyTorch版と文章・話者表現や最終波形に数値差があります。GPUやライブラリをまたぐビット一致は保証しません。
- 透かしの埋め込みに失敗した場合は音声を返しません。短い発話などで検出器が識別子を復元できないことがあります。
- 初回や新しい形状では初期化やグラフ構築に時間がかかります。専用化の適用状況は `dispatch`、`attention`、`watermark_path` で確認できます。設定が合わない場合にもRF40と電子透かしを維持します。

## ライセンス

本プロジェクトのコードは[MIT](LICENSE)です。[第三者の著作権表示](THIRD_PARTY.md)と[各モデルの利用条件](docs/MODELS.md)を確認してください。本人の明示的な同意のない声の模倣や、他者を欺くための合成音声の生成に使用しないでください。

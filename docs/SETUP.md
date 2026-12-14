# セットアップと読み上げ

v0.1.0 はソースコードで配布しています。ビルド、初回のモデル取得・変換、音声合成まで、Python、PyTorch、LibTorch、Hugging Face CLI は不要です。

## 必要なもの

Linux x86-64 を対象とし、WSL2 と RTX 3070（8 GiB）で確認しています。NVIDIA Ampere（SM80）以降を想定していますが、ほかのGPUとWindowsネイティブでの動作は未確認です。

| 用途 | 確認した構成 |
|---|---|
| ビルド | [Rust 1.100.1](../rust-toolchain.toml)、Cargo、C++17対応コンパイラ、CUDA Toolkit 13.2（`nvcc` と `ptxas`） |
| 実行 | NVIDIAドライバ 610.88、cuBLAS・cuBLASLt 12.8.4.1、cuDNN 9.10.2.21 とそれらの依存ライブラリ |
| モデルの保存 | 約6.4 GiBのディスク空き容量に加え、ビルドと一時ファイル用の領域。[保存先による違い](MODELS.md#初回起動) |
| 初回取得 | インターネット接続、システムのCA証明書。必要なファイルが揃っていれば[オフラインで準備](MODELS.md#オフラインで使う)可能 |
| 再生・WAV保存 | FFmpeg の `ffplay` または `ffmpeg`。合成だけなら不要 |

## ビルドする

[リリースのソースコード](https://github.com/HTsulfuric/Irodori-TTS-CUDA/releases/tag/v0.1.0)を展開してそのディレクトリに移動するか、次のコマンドで取得します。WSL2 では Linux 側のホームディレクトリでの作業をおすすめします。

```bash
git clone --branch v0.1.0 --depth 1 https://github.com/HTsulfuric/Irodori-TTS-CUDA.git
cd Irodori-TTS-CUDA
```

以降はリポジトリの直下で Bash を使います。rustup を使う場合はプロジェクト内で Rust 1.100.1 に切り替わります。CUDA Toolkit のパスは環境に合わせてください。

```bash
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="$CUDA_HOME/bin:$PATH"
# ライブラリを標準の検索先以外に導入した場合は、下の行を環境に合わせて有効にします。
# source tools/cuda-libs.sh /path/to/cublas/lib /path/to/cudnn/lib /path/to/other/libs
cargo build --release --locked
```

- `libcuda.so`、`libcublas.so`、`libcublasLt.so`、`libcudnn.so` が見つからない場合は、[補助スクリプト](../tools/cuda-libs.sh)に各ライブラリがあるディレクトリを渡します。別のシェルで実行するときも同じ `source` 行を実行してください。
- CUDA Toolkit のコンパイラと実行時の cuBLAS は別に指定できます。CUDA Toolkit 13 付属の cuBLAS 13 だけでは RTX 3070 の専用設定に一致しません。[専用設定と共通処理の切り替え](DEVELOPMENT.md#ビルド構成)を参照してください。
- CUDA から見える先頭のGPUを1枚使います。複数ある場合は起動前に `CUDA_VISIBLE_DEVICES` で指定できます。

## 一文を合成する

[モデルの利用条件](MODELS.md#配布元と利用条件)を確認し、話者本人の明示的な同意を得た録音を用意してください。人を欺く目的での使用は禁止されています。録音は48 kHz、モノラル、整数PCM16またはPCM24のWAVで、1本あたり0.4〜10秒です。[複数の録音](WORKER.md#参照音声)も使えます。

```bash
BIN=./target/release/irodori-cuda
MODELS=models
REF=./speaker.wav

"$BIN" --models "$MODELS" "$REF" '今日は早かったね。' reply.pcm
ffplay -nodisp -autoexit -f s16le -ar 48000 -ac 1 reply.pcm
```

初回はモデルを自動で取得・変換します。先に準備する場合は `"$BIN" prepare "$MODELS"` を実行してください。以降は `--offline` を付けて通信を禁止できます。

発話の長さは自動で決まります。たとえば次のコマンドでは長さを1.92秒、乱数のシードを39101に指定します。シードを省略すると毎回ランダムに選びます。

```bash
"$BIN" --offline --seconds 1.92 --models "$MODELS" "$REF" '今日は早かったね。' 39101 fixed.pcm
```

## 音声をWAVで保存する

出力はWAVヘッダーのない48 kHz、モノラル、符号付きPCM16LEです。次のコマンドでWAVファイルに保存できます。合成コマンドとこの例は既存のファイルを上書きしません。

```bash
ffmpeg -n -f s16le -ar 48000 -ac 1 -i reply.pcm -c:a pcm_s16le reply.wav
```

## 入力の上限と出力の注意点

- 本文は正規化前のUTF-8で4,096バイトまで、先頭記号を含めて2〜128トークンです。タグやスタイル指定、MF版、学習には対応していません。
- 自動長は13〜500フレーム（25 Hz）、秒数指定は0より大きく20以下です。0.5秒未満は0.5秒に切り上げます。末尾の無音判定で実際の音声が短くなることがあります。長い文章は句点などで区切ってください。
- 同じシードでも公式PyTorch版と文章・話者の内部表現や最終波形に数値差があります。GPUやライブラリをまたぐビット一致は保証しません。
- 電子透かし（SilentCipher、識別子 `IRDTS`）の埋め込みに失敗すると音声を返しません。短い発話などでは検出器が識別子を復元できないことがあります。

[使い方に戻る](../README.md) ・ [モデルの管理](MODELS.md) ・ [連続して読み上げる](WORKER.md)

# ビルド、検証、GPUごとの最適化

## ビルド構成

[ホスト側のツールチェーン](../rust-toolchain.toml)はRust 1.100.1です。通常のビルドではCargoとCUDA Toolkitを使用します。開発時の整形と静的検査には `rustup component add --toolchain 1.100.1 rustfmt clippy` を使用できます。末尾のcuda-oxideによるIRの再生成だけは同ツール指定のRust 1.99.1を明示します。

[ビルドスクリプト](../build.rs)がCUDAの生成物をCargoの `OUT_DIR` に作り、実行ファイルに埋め込みます。通常のビルドでは `CUDA_HOME/bin` の `nvcc` と `ptxas` を使用します。`CUDA_HOME` 未設定時はPATHから検索します。ヘッダーが別の場所にある環境では `CUDA_INCLUDE_DIR` を指定できます。コンパイラを変更した場合は新しい `CARGO_TARGET_DIR` を使うと確実です。

| 対象 | 入力と選択方法 |
|---|---|
| 共通CUDA | [共通カーネル](../cuda/common/kernels.cu)と[Rust由来のPTX](../cuda/device/kernels.ptx)。SM8xにはsm_80 cubin、以降の世代にはcompute_80 PTXをドライバでJIT |
| 専用投影 | [行列積](../cuda/rtx3070/dense.cu)と[融合SwiGLU](../cuda/rtx3070/glu.cu)を採用表のタイルと積算順で実体化。48フレーム前半のQKVGだけはRust製の `q_rust` |
| Attention | [12クエリを共有する処理](../cuda/common/attn.cuh)。専用の長さでキー数256以下と257〜512の処理を分け、それ以外では共通処理 |
| 透かし | [96チャネル畳み込み](../cuda/rtx3070/gate96.cu)を適合環境で使用。対象外の幅ではcuDNN |
| ホスト | [セッション](../src/lib.rs)、[CUDAとcuBLAS](../src/gpu.rs)、[cuDNN](../src/conv.rs)、[RF40とCUDA Graphs](../src/rf.rs) |

既定のCargo featureは `sm86` です。実行時は[選択処理](../src/tuned.rs)が[プロファイル](../cuda/rtx3070/profile.json)のGPU名、SM、SM数、cuBLAS・cuDNNのバージョンを照合します。専用カーネルの選択条件にモデルの値やパックのSHA-256は含めません。選択表のハッシュは単体テストで照合します。適合するRTX 3070では13〜128フレームの前後半を個別に選びます。専用経路の中でも個々の投影がcuBLASを使う場合があります。実行時の探索はありません。

- `--common` で共通経路を強制します。`--common-ptx` はSM8xでも共通PTXのJITを使います。
- `--profile cuda/rtx3070/profile.json` は組み込んだプロファイルと同じ内容の場合に専用化を許可します。外部からカーネルや任意の起動寸法は読み込みません。
- `cargo build --release --locked --no-default-features` でSM86専用モジュールを含まない実行ファイルを作れます。共通カーネルにもCUDA Toolkitが必要です。

## 初回変換の保守

[取得と検証](../src/prepare/assets.rs)はモデルの入力をSHA-256で固定します。Hubからの取得には `hf-hub` の同期APIを使います。固定コミットのキャッシュとローカルファイルは先に検査し、オフラインではTLSクライアントを作成しません。DACVAEとSilentCipherの[配置表](../src/prepare/layout.txt)の各行は出力キー、FP32データの先頭バイト位置、必要なら正規化ゲインの先頭バイト位置です。ゲインの長さは出力形状の先頭次元です。配布元のリビジョンを変更する場合は、格納方式・形状・順序と設定も確認し、ハッシュと配置表を一緒に更新してください。バイト位置は他のチェックポイントには流用できません。

[時刻条件](../src/prepare/schedule.rs)は20回ずつ系列数を3から1に切り替えます。前半のバイアス付き投影はcuBLASLtを使い、利用できない場合はcuBLASの加算付き行列積へ戻します。[CUDA処理](../cuda/common/prepare.cuh)は時刻埋め込み、重みの正規化、サンプリング周波数の変換係数を生成します。[周期Hann窓](../src/prepare/hann4096.txt)は4096点の非学習係数です。FP32で余弦を求めた際の処理系による丸め差を避けるため、参照環境の固定値をテキストで収録しています。単体テストで解析式との差を検査します。

## 検証

[利用環境](../README.md)を用意し、ルートで実行します。通常の単体テストにはモデルや録音を使いません。リンク用のCUDAライブラリは必要です。

```bash
cargo fmt --check
rustfmt --edition 2024 --check tools/emit_ptx.rs
cargo test --locked --release
cargo test --locked --release --no-default-features
cargo clippy --locked --release --all-targets -- -D warnings
```

GPUの[結合テスト](../tests/worker.rs)は入力を明示して実行します。`IRODORI_REF` には単一WAVまたは[複数参照のJSON](WORKER.md#参照音声)を指定できます。自動選択と共通経路で同じ要求列を実行し、透かし後のPCMをメモリ上でバイト比較します。適合する3070では実際に専用経路が選ばれることも検査します。ほかのGPUや専用処理なしのビルドでは両方とも共通経路です。

13・34・35・48・128・129フレーム、256キーを超える入力、異なる原稿への切り替え、不正入力からの復帰、自動長、PCMのフレーミングを確認します。48組の保持枠を超えた後、最初の要求を再送して再構築と出力一致を検査します。

```bash
# GPUのみで専用プールと既存プールの独立性を確認
cargo test --release --locked --lib retention_is_local_to_each_stream -- --ignored

export IRODORI_PACK="$PWD/models/pack.safetensors"
export IRODORI_TOKENIZER="$PWD/models/tokenizer/tokenizer.json"
export IRODORI_REF=/path/to/speaker.wav
cargo test --release --locked --test worker -- --ignored
```

個別に経路を比較する場合は次のように実行します。出力先には空のディレクトリを使います。診断の `dispatch.path` と `reason` も確認してください。GPU・ライブラリが異なる環境では結果の差と条件を記録します。

```bash
out=$(mktemp -d)
bin=./target/release/irodori-cuda
args=("$IRODORI_PACK" "$IRODORI_TOKENIZER" "$IRODORI_REF" '今日は早かったね。' 39101)
"$bin" --seconds 1.92 "${args[@]}" "$out/auto.pcm"
"$bin" --common --seconds 1.92 "${args[@]}" "$out/common.pcm"
sha256sum "$out/"*.pcm
cmp "$out/auto.pcm" "$out/common.pcm"
```

## 別のGPUや長さを追加する

1. **共通経路を測る。** GPU名、SMとSM数、ドライバ、CUDA Toolkit、cuBLAS、cuDNN、モデルとパックのSHA-256を記録します。単独GPUで同じ参照、原稿、seed、発話長を固定します。参照や話者特徴をPRに載せる必要はありません。
2. **対象を絞る。** RF前半20回は行数 `3 × frames`、後半20回は `frames`。12ブロックでQKVG、Attention出力、MLP入力とSwiGLU、MLP出力を分け、GPU時間を確認します。グラフ構築時と再利用時を別に測ります。
3. **候補を比較する。** タイル、ワープ分割、共有メモリの段数、積算順を変えます。端数行を含む実入力で範囲外アクセスがないこと、重み・条件更新・RF40・透かしの設定が維持されることを確認します。両フェーズで投影結果を共通処理と照合します。同じ環境での出力一致を確認できない形状は共通処理を残します。
4. **採用設定を登録する。** [投影表](../cuda/rtx3070/dispatch.json)は `[系列数, フレーム数, 演算名, 関数名]`、[SwiGLU表](../cuda/rtx3070/glu.json)は `[系列数, フレーム数, 設定配列]` です。関数名の数値部分と設定配列は `BM, BN, WM, WN, stages, K, N, order[, policy]` の順です。`order` は各CUDAテンプレート内の積算方法、`policy` はビルド時の先読みとループ展開です。表の `source` は対応するCUDAソースのSHA-256です。ソースを変更したら再検証後に更新し、最後に両表のファイル全体のSHA-256をプロファイルへ反映します。
5. **GPU別に分離する。** 別GPUへの追加は別のモジュール、選択表、適合判定とビルド設定に分けます。既存のプロファイルを緩めると、未確認の組合せでも専用処理が動きます。設定不一致、欠落、対応範囲内外で共通経路への復帰を検証してください。
6. **PRに再現条件を添える。** 13、34、35、48、128、129フレーム、可変長の連続送信、同一形状で異なる文の再送を含めます。単体のGPU時間と、常駐時に要求を送ってから最初のPCMと最後のPCMを受信する時間を分け、件数、中央値、p95、グラフ再利用率、メモリ使用・予約ピーク、出力差を報告してください。重み、録音、生成音声、探索ログ、ビルド済みバイナリは含めません。

## Rust製GPU関数を変更する場合のみ

[RMSNorm](../cuda/device/src/main.rs)と[48フレーム用QKVG](../cuda/device/src/q.rs)はcuda-oxideからNVVMで生成しています。通常のCargoビルドは同梱のテキストPTXをアセンブルするので、この手順は不要です。

```bash
git clone https://github.com/NVIDIA/cuda-rust.git cuda/cuda-rust
git -C cuda/cuda-rust checkout --detach 6450374d9b346a46c0de11f283ebd4d8db036622
```

[指定リビジョンの導入手順](https://github.com/NVIDIA/cuda-rust/tree/6450374d9b346a46c0de11f283ebd4d8db036622/cuda-oxide)に従ってRust 1.99.1、cargo-oxide、コード生成バックエンド、libNVVMとnvJitLinkを用意します。下記の最初のコマンドで `irodori_device.ll` を作り、続いてRustの変換ツールでcompute_80向けのPTXを再生成します。確認環境では前段がCUDA 13.5、PTX出力はlibNVVM 13.2.86です。ライブラリの位置は環境に合わせて指定してください。

```bash
(cd cuda/device && CUDA_OXIDE_DEVICE_ARCH=sm_86 cargo +1.99.1 oxide build --arch sm_86 --no-fmad --materialize-cubin)
NVVM_LIB=/path/to/cuda-13.2/lib
mkdir -p target
rustc --edition=2024 tools/emit_ptx.rs -C link-arg="$NVVM_LIB/libnvvm.so.4" -o target/emit-ptx
LD_LIBRARY_PATH="$NVVM_LIB:${LD_LIBRARY_PATH:-}" target/emit-ptx
cargo test --locked --release
```

再生成で共有メモリの内部シンボル名が変わる場合があります。PTXのターゲット、エントリ名、出力とGPU時間を確認し、対応するRustソースとPTXを同時に更新してください。

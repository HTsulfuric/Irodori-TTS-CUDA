# モデルの取得とローカル変換

通常版v5 Small RF40の推論用パックを利用者のPCで作ります。初回のモデル取得、変換、合成にPython、PyTorch、Hugging Face CLIは不要です。変換には対応GPUを使用します。発話の本文、話者の録音や特徴量はモデル準備に使用しません。

## 配布元と利用条件

- [Irodori-TTS v5 Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) はMIT表記です。モデルカードは、本人の明示的な同意を欠く声の複製・なりすましと、人を欺く目的での生成や偽情報の流布を禁じています。使用前に原文を確認してください。
- [Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim) はモデルカードでMITと表示されています。
- [SilentCipher](https://huggingface.co/Sony/SilentCipher) は44.1 kHzモデルを使用します。[実装のMITライセンス](https://github.com/sony/silentcipher/blob/master/LICENSE)と学習済み重みの扱いを区別してください。チェックポイントの条件には[配布元への確認事項](https://github.com/sony/silentcipher/issues/9)があります。本プロジェクトは重みの再配布許諾を提供しません。

公式の重み、変換後のパック、参照音声、話者特徴は配布物に含めていません。パックには電子透かしの埋め込み用の学習済みパラメータが含まれます。取得が必要なときだけ利用者のPCから公式配布元に接続します。商用利用や生成音声の扱いは各配布元の条件を確認してください。

## 初回起動

[ビルド](SETUP.md#ビルドする)後、ハードリンクとファイルロックが使えるローカルのLinuxファイルシステムを用意します。Hubキャッシュとモデル用ディレクトリが同じファイルシステムの場合、空の状態から元データ約4.83 GiBと変換済みパック約1.51 GiBを保存します。ビルドとXetの一時領域には別途空き容量が必要です。WSLではLinux側のホームディレクトリなどが使えます。

```bash
BIN=./target/release/irodori-cuda
"$BIN" prepare models
```

合成やワーカーの起動時に `--models models` を指定すると、同じ準備が自動で行われます。待ち時間を避けたい場合は先に上記を実行してください。別の場所に保存したい場合は `models` をそのディレクトリに置き換えます。話者、文章、seedを変えても同じパックを使えます。

1. [取得処理](../src/prepare/assets.rs)が3つの配布元とリビジョンを固定し、[hf-hub 1.0.0](https://docs.rs/hf-hub/1.0.0/hf_hub/) で不足分だけを取得します。元ファイルは[6件のSHA-256](../tools/inputs.sha256)とサイズで検査します。モデル本体とトークナイザー、DACVAE、SilentCipherの設定と埋め込み用2ファイルです。
2. [変換処理](../src/prepare/mod.rs)がRF40の時刻ごとの係数、DACVAEの正規化済み重み、SilentCipherの重み、STFT窓とリサンプリング係数を用意します。チェックポイント内のpickleは実行しません。検査した特定リビジョンに対応する[位置情報](../src/prepare/layout.txt)からFP32データを読みます。
3. [716テンソルの名前・形状・型](../schema.txt)を検査し、パックを同じディレクトリ内の一時ファイルから確定します。既存ファイルは上書きしません。失敗時は原因を解消して再実行してください。取得済みの正常なファイルは再利用されます。指定したディレクトリに破損したファイルがある場合は、新しいディレクトリを使ってください。Hubキャッシュ自体が検査に失敗する場合は、別の空の `HF_HUB_CACHE` で再取得できます。

## Hugging Faceの共通キャッシュ

`models` 内のファイルを優先し、次に[共通キャッシュ](https://huggingface.co/docs/huggingface_hub/en/guides/manage-cache)の同じリビジョンを探します。既定の場所は `~/.cache/huggingface/hub` です。`HF_HUB_CACHE` または `HF_HOME` で変更できます。公式実装が使う `sony/silentcipher` と `Sony/SilentCipher` の両方を認識します。パックが既にあるときはトークナイザーだけが必要です。

- 同じファイルシステムでは検証済みの実体へのハードリンクを作ります。キャッシュ側を削除してもモデル用のリンクは残ります。**リンクした元ファイルを直接書き換えると共通キャッシュにも反映されます。** 元ファイルは読み取り専用として扱ってください。
- ファイルシステムが異なる場合は検証した内容をコピーします。その場合、モデル用ディレクトリとは別に共通キャッシュにも元データ分の容量が必要です。
- 取得先は `https://huggingface.co` に固定しています。公開モデルのためログインは不要です。オンライン取得時はクライアントが環境の `HF_TOKEN` や保存済みトークンを参照できます。これを避けるには `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` を指定します。参照音声と入力文は送信しません。

## オフラインで使う

取得だけを先に実行し、通信せずに変換・合成できます。取得のみのコマンドはCUDAを初期化しませんが、実行ファイルの共有ライブラリは必要です。

```bash
BIN=./target/release/irodori-cuda
REF=./speaker.wav
"$BIN" download models
"$BIN" prepare --offline models
"$BIN" --offline --models models "$REF" '今日は早かったね。' 39101 offline.pcm
```

`--offline` または `HF_HUB_OFFLINE=1` を指定すると、通信せずに指定先と共通キャッシュだけを調べます。必要なファイルがなければ停止します。共通キャッシュに6件が揃っていれば、まだ存在しないモデル用ディレクトリも `prepare --offline` で作成できます。変換済みの環境で必要なのは `models/pack.safetensors`（約1.51 GiB）、`models/tokenizer/tokenizer.json` と利用者の参照です。キャッシュ利用時の `--models` はパックの構造とトークナイザーを検査します。従来の明示パス指定も利用でき、この形式での自動取得はありません。

```bash
"$BIN" models/pack.safetensors models/tokenizer/tokenizer.json "$REF" 'こんにちは。' 42 hello.pcm
```

## パックの形式と互換性

新規変換時はsafetensorsの `__metadata__` に `irodori_cuda` というキーでJSON文字列を保存します。[変換記録](../src/prepare/provenance.rs)には形式版 `format`（現在は1）、変換器の版、入力6ファイルのSHA-256、変換に使ったGPU名・SM・cuBLASとcuBLASLtの版が入ります。`mods3` ではRF前半の時刻条件を作る1,440回の投影について、cuBLASLtの成功回数とcuBLASへの切り替え回数を記録します。参照音声や原稿、ローカルパスは含めません。

ワーカー起動時の `pack` で内容を確認できます。キーのない旧パックは `{"format":0}` と表示し、従来のテンソル検査を通ればそのまま使えます。変換記録を追加したい場合は新しいディレクトリで `prepare` を実行します。現在のパックは書き換えません。

未知の形式版、壊れた変換記録、固定した入力ハッシュ一覧と一致しない版1のパックはGPUに読み込む前に拒否します。変換時と実行時のGPUやライブラリの違いだけでは拒否しません。専用経路の選択には実行時の環境を使います。

起動時の構造検査ではパック内の値の改変や破損をすべて検出できません。信頼できるローカルファイルを使用し、取得・変換・推論中に他のプログラムから書き換えないでください。任意のモデル、変更されたチェックポイントや学習済み重みの差し替えは検証対象外です。

[合成へ戻る](../README.md) ・ [ワーカー](WORKER.md) ・ [開発者向け検証](DEVELOPMENT.md)

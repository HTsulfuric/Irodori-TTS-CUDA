# 出所とライセンス

本プロジェクトは非公式の独立した実装です。以下の実装や設計を参照しています。各名称は対応するプロジェクトを識別するために使用しています。

| プロジェクト | 使用箇所 | 出所・表示 |
|---|---|---|
| [hf-hub](https://github.com/huggingface/hf-hub) | 公式チェックポイントの取得とキャッシュの場所の解決 | [Apache-2.0](https://crates.io/crates/hf-hub/1.0.0) |
| [Irodori-TTS](https://github.com/Aratako/Irodori-TTS/tree/671c62b078acc6477662488d12da8e5814029e45) | テキスト正規化、条件生成、RF推論、参照処理とモデル変換 | Copyright (c) 2026 Aratako ・ [MIT](licenses/Irodori-TTS.txt) |
| [SilentCipher](https://github.com/sony/silentcipher) と[公式環境で使われる実装](https://github.com/SesameAILabs/silentcipher/tree/d46d7d0893a583d8968ab3a6626e2289faec9152) | 透かしの処理と重みの対応関係 | Copyright (c) 2024 Sony Research Inc. ・ [MIT](licenses/SilentCipher.txt) |
| [DACVAE](https://github.com/facebookresearch/dacvae/tree/414c20785fc3a28373073ea8ef7a1316eeeaca6e) | 音声コーデックの構成と重みの正規化 | [Apache-2.0](https://github.com/facebookresearch/dacvae/blob/414c20785fc3a28373073ea8ef7a1316eeeaca6e/LICENSE) |
| [cuda-rust / cuda-oxide](https://github.com/NVIDIA/cuda-rust/tree/6450374d9b346a46c0de11f283ebd4d8db036622) | Rustで記述したGPU関数の組み込み演算とPTXの生成 | Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES ・ [Apache-2.0](licenses/cuda-rust.txt) |

[sttts-gui](https://github.com/kjranyone/sttts-gui) のゲート付き畳み込みに関する公開実装も最適化の参考にしました。本プロジェクトではCUDAカーネルを実装しています。

Rust依存パッケージは[ロックファイル](Cargo.lock)に記載しています。配布する場合は各依存パッケージについてもライセンスと表示条件を確認してください。CUDA Toolkit、ドライバ、cuBLAS、cuDNN等は各配布元から別途導入します。NVIDIAのライブラリ、公式のチェックポイント、音声データは同梱していません。[モデルの取得と利用条件](docs/MODELS.md)も参照してください。

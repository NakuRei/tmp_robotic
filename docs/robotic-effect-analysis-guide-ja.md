# ロボティック音声分析ガイド

この文書では、分析用 example が何を評価しているのか、
各パラメータが何を意味するのか、各 figure をどう読むのかを
日本語で整理します。

対象の example:

- [`examples/compare_ring_modulator_strengths.py`](../examples/compare_ring_modulator_strengths.py)
- [`examples/compare_vocoder_strengths.py`](../examples/compare_vocoder_strengths.py)

## 概要

両方の example は、基本的に同じ流れで動きます。

1. 元の WAV から 1 区間、1 チャンネルを抽出する
2. 同じ effect を複数の `mix` で適用する
3. 処理後の WAV を保存する
4. 比較用の figure を複数保存する

共通の見方は次のとおりです。

- `Original` が元音声
- `mix=...` が処理後の各 variant
- 灰色が元音声
- 色付きが処理後音声

これらの figure は、絶対評価よりも相対比較に向いています。
つまり次の 2 つを見るためのものです。

- 元音声からどれくらい変わったか
- どのような周波数構造が新しく入ったか、または弱くなったか

## 共通パラメータ

両方の example に共通している設定です。

### 入力音声と区間選択

- `filepath`
  - 解析対象の元 WAV ファイルです。
- `start_sec`
  - 抽出する区間の開始時刻です。
- `end_sec`
  - 抽出する区間の終了時刻です。
- `channel`
  - 抽出するチャンネルの 0 始まり index です。

これらは effect の性質を変えるものではありません。
どの音声、どの区間を比較するかを決めるための設定です。

### effect の強さ

- `mix`
  - dry / wet の比率です。
  - `0.0` は元音声のみです。
  - `1.0` は fully processed です。

両 example とも、この `mix` が「強さ」の主軸です。

### スペクトル解析の分解能

- `n_fft`
  - スペクトルとスペクトログラムに使う FFT サイズです。
  - 大きいほど周波数分解能は高く、時間分解能は粗くなります。
- `hop_length`
  - 解析フレームのステップ幅です。
  - 小さいほど時間方向のサンプリングが細かくなります。

これらは解析の見え方を変える設定であり、
処理後音声そのものは変えません。

### 出力先

- `output_filepath`
  - メイン比較 figure の保存先です。
- `analysis_output_filepath`
  - effect 固有の証拠を見る figure の保存先です。
- `output_directory`
  - WAV や summary figure の保存先ディレクトリです。

## 共通の figure

両 example で共通して出力される figure です。

### `comparison.png`

この figure は 3 列構成です。

- waveform
- spectrum
- spectrogram

それぞれの意味:

- Waveform
  - 時間波形です。
  - 音が変わったこと自体は見やすいです。
  - ただし、どの effect かを特定するには向きません。
- Spectrum
  - 区間全体の平均的な周波数分布です。
  - どの周波数帯にエネルギーが増減したかを見るのに向いています。
- Spectrogram
  - 周波数成分が時間的にどう変わるかを見ます。
  - 新しい線状成分、帯域構造、周期構造の変化を追いやすいです。

各行のラベルに出る値:

- `RMS Δ`
  - 元波形との差分の RMS です。
  - 平均的にどれくらい変わったかを表します。
- `Peak Δ`
  - 元波形との差分の最大絶対値です。
  - 局所的にどれくらい大きな差が出たかを表します。

これらは汎用の差分量です。
「どれだけ変わったか」は分かりますが、
「何の effect か」までは直接は分かりません。

### `hnr_summary.png`

各 variant の平均 HNR を棒グラフで比較します。

HNR の意味:

- HNR は harmonic-to-noise ratio です。
- この example では自己相関ベースの近似値を使っています。
- 値が高いほど、周期性や harmonic 構造が強いことを意味します。
- 値が低いほど、自然な voiced 構造が弱いことを意味します。

何を評価しているか:

- effect によって、自然な音声らしい周期構造がどれだけ崩れたか

見方:

- `Original` より下がっていれば、音声の自然な voiced 性が
  弱くなったと読めます。

注意点:

- HNR は effect 固有の指標ではありません。
- 別の effect でも下がることがあります。

### `spectral_flatness_summary.png`

各 variant の平均 spectral flatness を dB で比較します。

spectral flatness の意味:

- スペクトルの幾何平均と算術平均の比です。
- `0 dB` に近いほど平坦で、ノイズっぽいスペクトルです。
- 大きく負になるほど、ピークの立った tonal なスペクトルです。

何を評価しているか:

- 処理によって、スペクトルがどれだけ平坦化したか
- どれだけノイズっぽくなったか

見方:

- `0 dB` 側に上がると、より平坦でノイズっぽくなっています。
- より負の方向に下がると、特定周波数にエネルギーが集まっています。

注意点:

- これも effect 固有ではありません。
- 合成っぽい音が必ずしも flat になるとは限りません。

### `inharmonicity_summary.png`

各 variant の平均 inharmonicity を比較します。

この example における inharmonicity の意味:

- フレームごとに推定した harmonic series から外れた場所に、
  どれだけエネルギーがあるかを見ています。
- `0` に近いほど harmonic な構造にエネルギーが集まっています。
- 値が大きいほど、harmonic series から外れた成分が多いです。

何を評価しているか:

- voiced 音声として不自然な非 harmonic 成分が
  どれだけ増えたか

見方:

- `Original` より高ければ、より不自然な周波数構造に
  なっている可能性があります。

注意点:

- voiced 区間で特に意味が出やすい指標です。
- 無声音や息成分が多い区間では、もともと harmonic ではありません。

## リングモジュレーター版

対象ファイル:

- [`examples/compare_ring_modulator_strengths.py`](../examples/compare_ring_modulator_strengths.py)

### 追加パラメータ

- `carrier_frequency_hz`
  - 変調に使う正弦波 carrier の周波数です。
  - sideband がどこに出るかを決める最重要パラメータです。
- `analysis_max_frequency_hz`
  - ring-modulation evidence figure の表示上限周波数です。
- `analysis_peak_count`
  - 元音声の基準ピークとして何本使うかを決めます。

### effect 固有の figure

- `sideband_analysis.png`

これはリングモジュレーターにとって最も重要な証拠 figure です。

左列:

- 元スペクトルと処理後スペクトルの重ね描き
- 灰の破線は元音声の主要ピーク
- 点線は `peak - carrier` と `peak + carrier` の期待位置

右列:

- `processed - original` の dB 差分
- expected sideband の位置で正に盛り上がっていれば、
  そこに新しいエネルギーが出たことを意味します

何を評価しているか:

- リングモジュレーションでは、元の周波数成分 `f` から
  `f - carrier_frequency_hz` と `f + carrier_frequency_hz` が出ます
- したがって、複数のピークに対して同じ `±carrier` オフセットで
  エネルギーが増えていれば、リングモジュレーションの強い証拠です

### リングモジュレーター固有の summary

- `sideband_energy_summary.png`

意味:

- expected sideband 付近のエネルギーが、
  元ピークに対してどれくらい大きいかを見ています

見方:

- 高いほど sideband が強い
- つまりリングモジュレーターらしさが強い

## ボコーダー版

対象ファイル:

- [`examples/compare_vocoder_strengths.py`](../examples/compare_vocoder_strengths.py)

### 追加パラメータ

- `carrier_frequency_hz`
  - carrier 波形の基本周波数です
  - 今の example では sawtooth carrier のピッチです
- `n_bands`
  - channel vocoder の analysis/synthesis band 数です
  - 多いほど spectral envelope を細かく表現できます
- `frequency_range_hz`
  - vocoder filter bank の下限 / 上限です
  - どの周波数帯を envelope 抽出に使うかを決めます
- `envelope_smoothing_ms`
  - 包絡抽出の smoothing 時定数です
  - 小さいほど速い変化を追いやすく、
    大きいほど滑らかで synthetic な動きになります
- `analysis_max_frequency_hz`
  - vocoder evidence figure の表示上限周波数です
- `analysis_harmonic_count`
  - carrier harmonic のガイド線を何本描くかを決めます

### effect 固有の figure

- `carrier_harmonic_analysis.png`

これはボコーダーにとって最も重要な証拠 figure です。

左列:

- 元スペクトルと処理後スペクトルの重ね描き
- 灰の破線は carrier frequency の整数倍です

右列:

- `processed - original` の dB 差分
- 破線近傍で正に盛り上がっていれば、
  carrier の harmonic comb が強く出てきたと読めます

何を評価しているか:

- channel vocoder は speech の envelope を carrier に載せるので、
  fine structure は元音声ではなく carrier 由来になります
- sawtooth carrier を使うと、出力は carrier の harmonic comb に
  整列しやすくなります
- したがって、carrier 周波数の整数倍にエネルギーが集まるなら、
  ボコーダーらしい構造が出ていると判断できます

### ボコーダー固有の summary

- `carrier_harmonic_energy_summary.png`

意味:

- 表示周波数範囲の中で、
  carrier harmonic 近傍にどれだけエネルギーが集まっているかを
  割合で見ています

見方:

- 高いほど、出力が carrier の harmonic structure に
  強く支配されています
- ボコーダーの確認には、ring-modulation の sideband 指標より
  こちらのほうが適しています

## 汎用指標と effect 固有指標

「不自然さ」の汎用指標:

- `RMS Δ`
- `Peak Δ`
- `HNR`
- `Spectral flatness`
- `Inharmonicity`

これらは、元音声からどれだけ自然な voiced 構造が崩れたかを
見るのに役立ちますが、
どの effect だったかまでは直接は分かりません。

effect 固有の指標:

- Ring modulator
  - `sideband_analysis.png`
  - `sideband_energy_summary.png`
- Vocoder
  - `carrier_harmonic_analysis.png`
  - `carrier_harmonic_energy_summary.png`

こちらは、それぞれの effect に固有な「指紋」に近いものです。

## 実際の読む順番

最短で判断するなら、次の順番がおすすめです。

1. `comparison.png` で全体の変化量を見る
2. effect 固有の analysis figure を見る
3. `HNR`, `flatness`, `inharmonicity` を補助情報として見る

effect ごとの見方:

- Ring modulator
  - `peak ± carrier` にエネルギーが出ているか
- Vocoder
  - carrier harmonic にエネルギーが集まっているか

## 注意点

- これらは汎用 detector ではなく、比較用の解析です
- 無音や無声音より、voiced 区間のほうが解釈しやすいです
- `start_sec`, `end_sec`, `carrier_frequency_hz`, `n_bands`,
  FFT 設定を変えると figure の見え方も変わります
- 指標が期待通りに動いたとしても、それだけで単独の証明にはなりません

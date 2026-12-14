# tatara ↔ YaneuraOu LayerStack net 変換

LayerStack net を tatara と YaneuraOu SFNN の間で相互変換する 2 つのツール:
`net_to_yo` (tatara → YaneuraOu) と `net_from_yo` (YaneuraOu → tatara)。どちらも
feature set と FT 出力 / 隠れ層の次元を入力の `arch_str` から自動検出するため、
追加の指定は要らない。対応 feature set / 次元とファイル形式は両ツール共通で、以下の
各節にまとめる。

## `net_to_yo` — tatara → YaneuraOu

tatara の LayerStack `.bin` を YaneuraOu の SFNN 評価ファイルへ変換する。routing の
flag は下の「bucket routing」節を参照。

```bash
cargo run --release -p net-to-yo -- \
  --input /path/to/tatara.bin \
  --output /path/to/eval/nn.bin \
  --assume-kingrank9   # progresskpabs で学習した net は --assume-progresskpabs
```

## `nnue-train` から直接出力

LayerStack を KingRank9 で学習する場合は、推論用 checkpoint を最初から YaneuraOu
SFNN 形式で出力できる。この出力は、同じ weights を tatara `.bin` に export してから
`net_to_yo` で変換した出力と byte 一致する。

```bash
cargo run --release -p nnue-trainer -- \
  --data /path/to/training.psv \
  --output /path/to/checkpoints \
  --output-format yaneuraou \
  layerstack --layerstack-head split-skip \
  --bucket-mode kingrank9
```

`--output-format` の既定値は `tatara`。`yaneuraou` は plain LayerStack (`--threat-profile`
付きも可、後述) のうち、`--bucket-mode` が `kingrank9` または合成 bucket token (`k3k3`、
`progress8`、`hand64z_k9k9_progress4` など) のものだけを受理し、`progresskpabs`、
`progresskpabsq16`、Simple、PSQT、EffectBucket は明示的にエラーにする。`--threat-profile` と
`routerft<R>ft<R>` の併用もエラー (FT 列の物理結合に Threat 列の配置が定義されていないため)。
学習 config から bucket routing mode を判定できるため、この経路では `--assume-kingrank9` は
不要。`progresskpabs` で学習した net は tatara `.bin` で出力し、
`net_to_yo --assume-progresskpabs` で変換する (bucket 数は 1 以上で上限なし)。合成 bucket で
学習した `.bin` は `net_to_yo --bucket-mode <token>` で変換し、router 成分があれば
`--router` (`routerkpabs<N>`) または `--router-ft-by-ft` (`routerft<R>ft<R>`) に学習時の
sidecar を渡す。

### Threat 特徴量付きの YaneuraOu 出力

`--output-format yaneuraou --threat-profile <profile>` で、Threat 特徴量付きの
YaneuraOu 形式 `nn.bin` を直接出力できる。profile は全種類 (`full`, `same-class`,
`same-class-major-pawn`, `step-attacker`, `full-symdedup`, `cross-side`) に対応する。

- **Threat 部分のレイアウトは rshogi / tatara と同一**: FT の LEB128 重み (base 部分のみ)
  の直後に、profile id が 0 (`full`) 以外のときだけ `u32 LE` の profile id、続けて
  Threat 重みを `i8` の raw (feature-major `[threat_index][ft_out]`) で置く。
  量子化は base FT と同じ `QA` (=127)、±127 に clamp する。
- **それ以外は YaneuraOu 形式を維持する**: ヘッダ (version / hash / arch 文字列)、
  FT hash、FT の LEB128 分割、progress / router block、`LayerStack` の fc 群は
  Threat 無しの出力と同一。Threat block は FT と progress / router block の間に入る。
- arch 文字列は `Features=HalfKA_hm2(Friend)[73305->1536x2],Threat=216720[,ThreatProfile=<id>],Network=...`
  となる (`[..]` は Threat を含まない base の次元数。profile 0 では `ThreatProfile=` を省略)。

| profile | id | Threat 次元数 |
|---|---|---|
| `full` | 0 | 216720 |
| `same-class` | 1 | 192640 |
| `same-class-major-pawn` | 2 | 173568 |
| `step-attacker` | 3 | 33408 |
| `full-symdedup` | 4 | 216720 |
| `cross-side` | 10 | 96320 |

YaneuraOu 側は、アーキテクチャ名に `threat` (profile 0) または `threat<id>`
(例: `threat4`) を付けたエディションでビルドする。
例: `YANEURAOU_EDITION=YANEURAOU_ENGINE_SFNN_halfkahm2_1536_15_32_progress8_threat4`。
nn.bin の `Threat=` / `ThreatProfile=` とビルドの profile が食い違うと、読み込み時に
エラーになる。

#### 部分幅の Threat (`--threat-width T`)

Threat 重みの列数が `T` になり、arch 文字列の Threat token の後ろに `,ThreatWidth=T` が付く
(全幅では付かない)。列の対応と並びは tatara `.bin` と同じ
([partial-threat-width.md](partial-threat-width.md))。YaneuraOu はエディション名の Threat
token に `w<T>` を付ける (`threatw512`、`threat4w512`)。

### DenseConcat の YaneuraOu 出力

`--layerstack-head dense-concat` も `--output-format yaneuraou` で出力できる。SplitSkip との違い:

- arch 文字列の `Network=` の直前に `Head=DenseConcat,` が入る。
- top hash と各 bucket の network hash は SplitSkip の値と `0x44434E43` の XOR。
- 構造名の H1 は `--l1` の値そのもの (SplitSkip は `--l1` - 1)。
- `fc_1` の重みの入力幅は `2*L1`、`fc_2` は `2*L1 + 2*L2`。

YaneuraOu はエディション名に `denseconcat` を付ける。例 (`--ft-out 2304 --l1 16 --l2 64
--threat-profile full-symdedup --threat-width 512`、`progress8`):
`YANEURAOU_ENGINE_SFNN_halfkahm2_2304_16_64_progress8_denseconcat_threat4w512`。
`routerft<R>ft<R>` との併用はできない。

`net_to_yo` / `net_from_yo` による後変換も、Threat (部分幅を含む) と DenseConcat に対応する。
`.bin` の arch 文字列の `Threat=` / `ThreatProfile=` / `ThreatWidth=` / `Head=DenseConcat` を
読み取り、学習時の `--output-format yaneuraou` と byte 一致する出力を書く
(`net_from_yo` は逆向き)。`routerft<R>ft<R>` との併用は変換できない。

## `net_from_yo` — YaneuraOu → tatara

`net_to_yo` の逆変換。YaneuraOu 形式で export された SFNN 評価ファイルを tatara の
quantised LayerStack `.bin` へ変換する。他の学習器が YaneuraOu 形式で出力した SFNN net
を tatara / rshogi でロードして評価・対局するのに使う。

```bash
cargo run --release -p net-from-yo -- \
  --input /path/to/eval/nn.bin \
  --output /path/to/tatara.bin \
  --assume-kingrank9   # progress kp abs の net は --assume-progresskpabs
```

feature set と次元は入力の `arch_str` (`ModelType=SFNNWithoutPsqt;Features=<name>…`)
から検出し、既定の `SFNN-1536-V2` と生成名の両綴りを受理する。`SFNNWithoutPsqt` で
ない (PSQT 付き)・未知 `Features`・`LayerStack` 数が Network 名の layer stack token と
食い違う入力は reject する。routing の flag は下の「bucket routing」節を参照。FT block の先頭が `_` 始まり (`_COMPRESSED_LEB128`) の入力も
受理する (先頭の `_` を 1 byte 読み飛ばし、共通の `COMPRESSED_LEB128` magic から読む)。
dense weight の 32 境界 padding 列は復元時に除去する。`net_to_yo` と同一の量子化・
レイアウト規則を用いるため、現行 format かつ `fv_scale=28` の `.bin` については
`tatara → net_to_yo → net_from_yo` の round-trip が元と byte 一致する。`fv_scale` を
省略した入力や 28 以外にした入力は、YaneuraOu SFNN 形式に値を保持する場所がないため、
`net_from_yo` が `fv_scale=28` を付けて書き戻す。legacy version header の `.bin` も
現行 header で書き直すため一致しない。

## bucket routing

量子化 `.bin` も YaneuraOu SFNN ファイルも bucket の選択規則を完全には自己記述しないため、
変換時は学習時の `--bucket-mode` に合わせて次のどちらか一方を必ず指定する。

| 学習時の `--bucket-mode` | flag | YaneuraOu の Network 名 | LayerStack 数 |
|---|---|---|---|
| `kingrank9` | `--assume-kingrank9` | `SFNN-1536` / `SFNN_<key>_<ft>_<h1>_<h2>_K3K3` | 9 |
| `progresskpabs` | `--assume-progresskpabs` | `SFNN_<key>_<ft>_<h1>_<h2>_PROGRESS<N>` (N=1 は suffix なし) | N (1〜9) |

progress kp abs の評価ファイルを YaneuraOu で使うときは、学習に使った進行度係数
(`progress.bin`、[進行度係数の用意](progress-bin.md)) を `nn.bin` と同じ directory に置き、
`YANEURAOU_ENGINE_SFNN_<key>_<ft>_<h1>_<h2>_progress<N>` で build する。YaneuraOu の
アーキ生成器が受理する progress bucket 数は 2 / 3 / 4 / 8 / 16 / 32。tatara は
1〜64 bucket で学習でき、`net_to_yo` が対応する 1〜9 bucket の範囲でアーキ生成器と
共通する progress build は 2 / 3 / 4 / 8。N=1 は suffix なしの
`YANEURAOU_ENGINE_SFNN_<key>_<ft>_<h1>_<h2>` (単一 LayerStack) で使え、`progress.bin` は要らない。
進行度の計算方法 (f32 か、係数と閾値を 65536 倍した整数か) は YaneuraOu の build によって
異なり、整数で計算する build では bucket 境界ちょうど付近の局面で tatara の f32 計算と
選ぶ bucket が異なり得る。

`_progress<N>` build は N stack だけを読み、残りがあるファイルはロードに失敗する。一方、
YaneuraOu の派生実装には、9 stack の `_K3K3` 名の評価ファイルを読み、先頭 N 枠を進行度で
選ぶ build もある。`net_from_yo --assume-progresskpabs` はこの形式も受理し、9 bucket の
`.bin` として書き出す。このとき元の progress bucket 数 N はどちらのファイルにも記録されない。
tatara の評価・学習ツールは保存された bucket 数 (9) で進行度を等分するため、N < 9 の net では
選ぶ bucket が元の build と変わり、元の評価を再現できない。rshogi では `LS_PROGRESS_BUCKETS=<N>`
で保存数より少ない bucket 数を指定でき、`LS_BUCKET_MODE=progresskpabsq16` で整数の進行度
計算を選べる。

## 合成 bucket (`--bucket-mode`)

hand / king / progress / router / `wsb` を組み合わせた net は、学習時の `--bucket-mode` token
を `net_to_yo --bucket-mode <token>` にそのまま渡して変換する (`--assume-*` とは排他)。
LayerStack 数は token の総 bucket 数 (`wsb` の共有 bucket を含む) で、入力 `.bin` と一致
しなければエラーになる。Network 名には token の正規形が入る。

量子化 `.bin` は LayerStack の重みしか持たないため、token の成分ごとに補助ファイルが要る。
学習が `{net_id}-{sb}.bin` と同時に書く sidecar を、変換時は `--input` と同じ stem のものから
自動で探す。flag で明示すればそちらが優先される。

| token の成分 | flag | 自動で探す sidecar |
|---|---|---|
| `progress<N>` | `--progress` | `<input>.progress.bin` |
| `routerkpabs<N>` | `--router` | `<input>.router.ckpt` |
| `routerft<R>ft<R>` | `--router-ft-by-ft` | `<input>.router-ftbyft.ckpt` |

- `progress<N>` の係数は出力へ埋め込まれる。学習に使った `progress.bin` を渡すこと
  (指定が無いと係数 0 の進行度になるため、sidecar も見つからなければエラーにする)。
- `routerft<R>ft<R>` の router 重みは評価 net の Feature Transformer へ列方向に結合され、
  出力の物理 FT 幅は `ft_out + R` になる。router の候補数は token の `R * R` で、LayerStack
  総数 (`progress4_routerft2ft2_wsb` なら 20) とは独立。物理 FT 幅は 32 の倍数が必要。
- spec bucket、PSQT、EffectBucket は YaneuraOu に受け皿が無く、変換できない。Threat (部分幅を含む)
  と DenseConcat は `.bin` の arch 文字列から復元して変換する (`routerft<R>ft<R>` との併用は不可)。

```bash
cargo run --release -p net-to-yo -- \
  --input /path/to/net-100.bin \
  --output /path/to/eval/nn.bin \
  --bucket-mode progress8_routerkpabs16_wsb
```

## 対応する feature set と次元

tatara の 5 feature set はいずれも YaneuraOu SFNN feature と同一の
Apery-BonaPiece index 規約で恒等一致するため、重みを並べ替えずそのまま移送できる。

| tatara feature set | YaneuraOu feature | `nnue_arch_gen.py` キー |
|---|---|---|
| `HalfKp` | `HalfKP(Friend)` | `halfkp` |
| `HalfKaSplit` | `HalfKA1(Friend)` | `halfka1` |
| `HalfKaMerged` | `HalfKA2(Friend)` | `halfka2` |
| `HalfKaHmSplit` | `HalfKA_hm1(Friend)` | `halfkahm1` |
| `HalfKaHmMerged` | `HalfKA_hm2(Friend)` | `halfkahm2` |

FT 出力次元 (`ft_out`)・L1 出力 (`l1_out`)・L2 出力 (`l2_out`) は任意で、YaneuraOu 側
は対応するアーキで build する (`YANEURAOU_ENGINE_SFNN_<key>_<ft_out>_<l1_out-1>_<l2_out>_k3k3`、
progress kp abs は末尾が `_progress<N>`)。KingRank9 の `HalfKaHmMerged` 1536-16-32 だけは
YaneuraOu の既定 `SFNN-1536` 構造名を出力し、それ以外は生成器と同じ名前を大文字で出力する。

## 変換できない入力

YaneuraOu SFNN に受け皿が無いため、次を含む `.bin` は明示的にエラーにする。

- PSQT / EffectBucket block を持つ net (`arch_str` に該当トークンがある)
- `routerft<R>ft<R>` と Threat または DenseConcat の併用
- routing と合わない bucket 数 (`--assume-kingrank9` は 9、`--assume-progresskpabs` は 1〜9)

前提として、YaneuraOu 側は `DISTINGUISH_GOLDS` 無効 (既定) で build する。有効
build は成駒を別 plane に置き feature 次元が変わるため index が一致しない。

## ファイル形式

YaneuraOu SFNNwoPSQT loader が要求する 4 つのハッシュ (version / top-level /
feature-transformer / network) は feature set・次元に依らず固定定数で、この値を
書き出す。version 以外の不一致は YaneuraOu 側で警告扱いになるが、ここでは生成済み
YaneuraOu ビルドと byte 一致する値を出力する。

FT の bias と weight はそれぞれ signed LEB128 block、dense 層は bias の i32 LE、
続いて canonical row-major (32 境界へ 0 padding) の i8 weight を読む。dense weight
と FT weight は YaneuraOu がロード時に実行用 SIMD layout へ並べ替えるため、変換
ファイルには並べ替え前の順序で格納する。

## FV_SCALE

量子化 scale は両形式とも FT が QA=127、dense weight が QB=64、dense bias が
QA×QB=8128 であり、変換時の scale 変更は行わない。YaneuraOu SFNN の architecture
string には `fv_scale` を保持する場所がないため、`net_to_yo` は値を移送しない。

tatara の LayerStack export は、`--fv-scale N` 指定時は `fv_scale=N` を書く。未指定の
plain sigmoid-MSE 学習では `round(QA×QB / --scale)` を書き、既定の `--scale 290`
なら 28 になる。WRM 学習では、評価値の換算係数が loss だけから一意に決まらないため
`fv_scale` token を省略する。値の確定後は `net-fv-scale` で tatara `.bin` の arch
string に直接書き込める。

`nnue-train --output-format yaneuraou` でも YaneuraOu SFNN ファイル内に `fv_scale` は
保存されないため、`--fv-scale` の有無は出力 byte に影響しない。評価時は YaneuraOu の
`FV_SCALE` option を目的の値に設定する。

```bash
cargo run --release -p net-fv-scale -- \
  --input /path/to/input.bin \
  --output /path/to/output.bin \
  --fv-scale N
```

token を削除する場合は `--fv-scale N` の代わりに `--remove` を指定する。`.bin` を
書き換えない場合は、読み込み前に YaneuraOu または rshogi へ
`setoption name FV_SCALE value N` を指定する必要がある。rshogi は token がなくても
エラーにせず `FV_SCALE_HALFKA=16` へ fallback するため、値を指定し忘れると評価値が
意図せず raw score ÷ 16 になる。`net_from_yo` は YaneuraOu SFNN から値を復元できない
ため、生成する tatara net には従来値の `fv_scale=28` を書く。

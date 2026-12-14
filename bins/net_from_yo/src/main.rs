use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use clap::{ArgGroup, Parser};
use nnue_format::layerstack_weights::{
    QA, QB, feature_spec_from_arch, pad32, read_leb128_tensor_i16,
};
use nnue_format::sidecar::{
    progress_sidecar_path, router_ft_by_ft_sidecar_path, router_sidecar_path,
};
use nnue_format::yaneuraou::{YO_PROGRESS_HASH, YO_ROUTER_KPABS_HASH};
use nnue_format::{LayerStackHead, LayerStackWeights, YaneuraOuRouting};
use shogi_features::bucket_mode::{BucketMode, RouterSubMode};
use shogi_features::progress_kpabs::SHOGI_PROGRESS_KP_ABS_NUM_WEIGHTS;
use shogi_features::router_ftbyft::{FtByFtLayout, RouterFtByFtWeights, split_ft_by_ft_columns};
use shogi_features::router_kpabs::RouterKPAbsWeights;
use shogi_features::{FeatureSet, FeatureSetSpec};

/// YaneuraOu SFNNwoPSQT ビルドが評価ファイルに埋め込む 4 つのハッシュ。SFNNwoPSQT
/// では feature set / 次元に依らず固定定数。version 以外は YaneuraOu 側で warning
/// 扱いだが、変換ツールとしては保守的に hard reject する。
const YO_VERSION: u32 = 0x7af3_2f16;
const YO_TOP_HASH: u32 = 0x3c20_3b32;
const YO_FT_HASH: u32 = 0x5f13_4ab8;
const YO_NETWORK_HASH: u32 = 0x6333_718a;
const YO_LEB128_PREFIX: u8 = b'_';

/// arch 由来次元の健全性ガード上限 (net_to_yo と対称)。実在アーキは十分収まり、
/// 壊れた arch 文字列 (巨大値) が overflow や過大 allocation を起こす前に弾く。
const MAX_FT_OUT: usize = 8192;
const MAX_HIDDEN_DIM: usize = 4096;
/// YaneuraOu SFNN KingRank9 の bucket 数。3x3 で常に 9。
const KINGRANK9_BUCKETS: usize = 9;
/// router / progress ブロックの重みは Q16.16 固定小数点 (`net_to_yo` の書き出しと対称)。
const Q16_SCALE: f64 = 65536.0;

/// tatara feature set と YaneuraOu SFNN feature の対応 (net_to_yo と対称)。
///
/// - `yo_name`: YaneuraOu `GetName()` (`Features=<yo_name>(Friend)[...]`)
/// - `gen_key`: `nnue_arch_gen.py` の feature キーワード
///   (非既定次元の `Network=SFNN_<gen_key>_<ft>_<h1>_<h2>_k3k3` に入る)
struct YoFeature {
    feature_set: FeatureSet,
    yo_name: &'static str,
    gen_key: &'static str,
}

const YO_FEATURES: [YoFeature; 5] = [
    YoFeature {
        feature_set: FeatureSet::HalfKp,
        yo_name: "HalfKP",
        gen_key: "halfkp",
    },
    YoFeature {
        feature_set: FeatureSet::HalfKaSplit,
        yo_name: "HalfKA1",
        gen_key: "halfka1",
    },
    YoFeature {
        feature_set: FeatureSet::HalfKaMerged,
        yo_name: "HalfKA2",
        gen_key: "halfka2",
    },
    YoFeature {
        feature_set: FeatureSet::HalfKaHmSplit,
        yo_name: "HalfKA_hm1",
        gen_key: "halfkahm1",
    },
    YoFeature {
        feature_set: FeatureSet::HalfKaHmMerged,
        yo_name: "HalfKA_hm2",
        gen_key: "halfkahm2",
    },
];

/// Network 構造名の layer stack token が示す LayerStack の並び。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LayerStackLayout {
    /// `_K3K3` または既定 `SFNN-1536`。9 stack。
    King3x3,
    /// `_PROGRESS<N>`。N stack。
    Progress(usize),
    /// token なし。1 stack。
    Single,
    /// `--bucket-mode` で指定した合成 bucket。stack 数は token の `total_buckets()`。
    Composite(BucketMode),
}

impl LayerStackLayout {
    fn stack_count(self) -> usize {
        match self {
            Self::King3x3 => KINGRANK9_BUCKETS,
            Self::Progress(buckets) => buckets,
            Self::Single => 1,
            Self::Composite(mode) => mode.total_buckets() as usize,
        }
    }
}

/// YaneuraOu arch 文字列から読み取った変換対象アーキ。
#[derive(Debug, Clone, Copy)]
struct DetectedArch {
    /// 検出した feature set (変換本体は `spec` を使う。テストで参照する)。
    #[allow(dead_code)]
    feature_set: FeatureSet,
    /// feature set に Threat (profile と幅) を反映した spec。
    spec: FeatureSetSpec,
    /// dense head (`Head=DenseConcat` token が無ければ SplitSkip)。
    head: LayerStackHead,
    ft_out: usize,
    l1_out: usize,
    l2_out: usize,
    num_buckets: usize,
    layout: LayerStackLayout,
}

#[derive(Parser)]
#[command(about = "Convert a YaneuraOu SFNN evaluation file to a tatara LayerStack net")]
#[command(group(
    ArgGroup::new("routing")
        .required(true)
        .args(["assume_kingrank9", "assume_progresskpabs", "bucket_mode"])
))]
struct Args {
    /// YaneuraOu nn.bin
    #[arg(long)]
    input: PathBuf,
    /// tatara LayerStack quantised .bin
    #[arg(long)]
    output: PathBuf,
    /// Assert that the net uses king-rank 9-bucket routing.
    /// Quantised `.bin` files do not record their bucket routing mode.
    #[arg(long)]
    assume_kingrank9: bool,
    /// Assert that the net uses progress kp abs routing (1-9 buckets).
    /// Accepts `..._PROGRESS<N>` and single-stack networks, which keep their stack
    /// count, and 9-stack `..._K3K3` files whose first N stacks are selected by
    /// progress. For the latter the original N is not recorded in the output and
    /// must be set separately when evaluating.
    #[arg(long)]
    assume_progresskpabs: bool,
    /// Composite bucket token string the input was built with (the `--bucket-mode` of
    /// `nnue-train`, e.g. `progress8`, `hand64z_k9k9_progress4`, `routerkpabs16_wsb`,
    /// `routerft4ft4`). It must equal the token in the file's Network name. The file must carry
    /// the blocks the token implies: the progress coefficients of a `progress<N>` token, the
    /// router weights of `routerkpabs<N>`, and the router columns merged into the Feature
    /// Transformer for `routerft<R>ft<R>`. The router weights and progress coefficients are
    /// written next to `--output` (see `--router-output`, `--router-ft-by-ft-output`,
    /// `--progress-output`) because a quantised `.bin` cannot hold them.
    #[arg(long, value_name = "TOKENS")]
    bucket_mode: Option<String>,
    /// Where to write the `routerkpabs<N>` router weights. Defaults to the sidecar next to
    /// `--output` with the same stem (`<output>.router.ckpt`), which `nnue-train --init-from` and
    /// `net_to_yo` pick up automatically.
    #[arg(long, requires = "bucket_mode")]
    router_output: Option<PathBuf>,
    /// Where to write the `routerft<R>ft<R>` router weights. Defaults to
    /// `<output>.router-ftbyft.ckpt`.
    #[arg(long, requires = "bucket_mode")]
    router_ft_by_ft_output: Option<PathBuf>,
    /// Where to write the `progress<N>` progress coefficients (`progress.bin` layout). Defaults
    /// to `<output>.progress.bin`.
    #[arg(long, requires = "bucket_mode")]
    progress_output: Option<PathBuf>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    if args.input == args.output {
        return Err("input and output must be different paths".into());
    }
    let source = match args.bucket_mode.as_deref() {
        Some(token) => {
            let mode = BucketMode::parse(token)
                .map_err(|error| format!("--bucket-mode {token:?} is invalid: {error}"))?;
            Source::Composite(mode)
        }
        None => Source::Assumed(routing_from_assertions(
            args.assume_kingrank9,
            args.assume_progresskpabs,
        )?),
    };

    let input = File::open(&args.input)?;
    let mut reader = BufReader::new(input);
    let net = read_yo_net(&mut reader, source)?;
    reject_trailing_data(&mut reader)?;

    let output = File::create(&args.output)?;
    let mut writer = BufWriter::new(output);
    net.weights
        .save_quantised(&mut writer, Some(nnue_format::layerstack_weights::FV_SCALE))?;
    writer.flush()?;

    if let Some(router) = &net.router {
        let path = args
            .router_output
            .clone()
            .unwrap_or_else(|| router_sidecar_path(&args.output));
        write_file(&path, |writer| router.write_to(writer))?;
        println!("router weights written to {}", path.display());
    }
    if let Some(router) = &net.router_ft_by_ft {
        let path = args
            .router_ft_by_ft_output
            .clone()
            .unwrap_or_else(|| router_ft_by_ft_sidecar_path(&args.output));
        write_file(&path, |writer| router.write_to(writer))?;
        println!("ft-by-ft router weights written to {}", path.display());
    }
    if let Some(progress) = &net.progress {
        let path = args
            .progress_output
            .clone()
            .unwrap_or_else(|| progress_sidecar_path(&args.output));
        write_file(&path, |writer| {
            progress
                .iter()
                .try_for_each(|w| writer.write_all(&w.to_le_bytes()))
        })?;
        println!("progress coefficients written to {}", path.display());
    }
    Ok(())
}

fn write_file(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>,
) -> io::Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    write(&mut writer)?;
    writer.flush()
}

fn routing_from_assertions(
    assume_kingrank9: bool,
    assume_progresskpabs: bool,
) -> io::Result<YaneuraOuRouting> {
    match (assume_kingrank9, assume_progresskpabs) {
        (true, false) => Ok(YaneuraOuRouting::KingRank9),
        (false, true) => Ok(YaneuraOuRouting::ProgressKpAbs),
        _ => invalid_input(
            "YaneuraOu SFNN files do not fully identify the bucket routing rule; pass exactly \
             one of --assume-kingrank9 or --assume-progresskpabs after confirming how the net \
             selects its LayerStack",
        ),
    }
}

/// 読み込みの前提。利用者が主張した bucket routing の規則。
#[derive(Debug, Clone, Copy)]
enum Source {
    /// `--assume-kingrank9` / `--assume-progresskpabs`。構造名の token を legacy の 3 種として
    /// 読み、評価ファイルに progress / router の block は無いものとする。
    Assumed(YaneuraOuRouting),
    /// `--bucket-mode`。構造名の token が一致し、token が示す block を全て持つファイルを読む。
    Composite(BucketMode),
}

/// 読み込んだ評価ファイルの中身。router 重みと progress 係数は量子化 `.bin` に入らないので、
/// LayerStack の重みとは別に返す。
struct YoNet {
    weights: LayerStackWeights,
    /// `routerkpabs<N>` の router 重み (dispatch 用 bias は推論側に無く、0)。
    router: Option<RouterKPAbsWeights>,
    /// `routerft<R>ft<R>` の router 重み (Feature Transformer の結合列から切り出したもの)。
    router_ft_by_ft: Option<RouterFtByFtWeights>,
    /// `progress<N>` の進行度係数 (`progress.bin` と同じ配列)。
    progress: Option<Vec<f64>>,
}

/// 構造名の layer stack token と利用者が主張した routing の整合を確認する。
/// 9 stack の `_K3K3` は、progress routing の net を 9 枠のまま書き出した評価ファイルにも
/// 使われる (先頭 N 枠を進行度で選ぶ YaneuraOu 派生 build がある) ため、progress の主張でも受理する。
fn check_routing(layout: LayerStackLayout, routing: YaneuraOuRouting) -> io::Result<()> {
    match (routing, layout) {
        (YaneuraOuRouting::KingRank9, LayerStackLayout::King3x3) => Ok(()),
        (YaneuraOuRouting::KingRank9, _) => invalid_data(format!(
            "--assume-kingrank9 requires a K3K3 network with {KINGRANK9_BUCKETS} LayerStacks, but the file has {} LayerStack(s) without a K3K3 token",
            layout.stack_count()
        )),
        (YaneuraOuRouting::ProgressKpAbs, _) => Ok(()),
    }
}

#[cfg(test)]
fn read_yo<R: BufRead>(reader: &mut R, routing: YaneuraOuRouting) -> io::Result<LayerStackWeights> {
    read_yo_net(reader, Source::Assumed(routing)).map(|net| net.weights)
}

fn read_yo_net<R: BufRead>(reader: &mut R, source: Source) -> io::Result<YoNet> {
    expect_u32(reader, YO_VERSION, "version")?;
    // top hash は head ごとに違う (DenseConcat は SplitSkip の値と XOR) ので、arch を読んでから照合する。
    let top_hash = read_u32(reader)?;

    let arch_len = read_u32(reader)? as usize;
    if arch_len == 0 || arch_len > 16_384 {
        return invalid_data(format!("invalid architecture string length: {arch_len}"));
    }
    let mut arch_bytes = vec![0_u8; arch_len];
    reader.read_exact(&mut arch_bytes)?;
    let arch = std::str::from_utf8(&arch_bytes).map_err(|error| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("architecture string is not UTF-8: {error}"),
        )
    })?;
    let composite = match source {
        Source::Assumed(_) => None,
        Source::Composite(mode) => Some(mode),
    };
    let detected = parse_yo_arch_with(arch, composite)?;
    let expected_top_hash = detected.head.hash(YO_TOP_HASH);
    if top_hash != expected_top_hash {
        return invalid_data(format!(
            "top-level hash mismatch: expected {expected_top_hash:#010x} for the {:?} head, got {top_hash:#010x}",
            detected.head
        ));
    }
    if let Source::Assumed(routing) = source {
        check_routing(detected.layout, routing)?;
    }

    expect_u32(reader, YO_FT_HASH, "feature-transformer hash")?;
    consume_optional_leb128_prefix(reader)?;

    read_yo_tensors(reader, &detected, composite)
}

/// [`parse_yo_arch_with`] を legacy の routing 主張 (構造名の token は none / `K3K3` /
/// `PROGRESS<N>` の 3 種) で呼ぶ。
#[cfg(test)]
fn parse_yo_arch(arch: &str) -> io::Result<DetectedArch> {
    parse_yo_arch_with(arch, None)
}

/// YaneuraOu `GetArchitectureString()` (`ModelType=SFNNWithoutPsqt;Features=<name>(Friend)
/// [<in>-><ft>x2],Network=<struct>{LayerStack=<n>}`) から feature set と次元を検出する。
/// PSQT 付き (`SFNNWithoutPsqt` でない) や未知 feature は変換不可として reject。
/// `composite` が `Some` のときは構造名の bucket token がそれと一致することを要求する。
fn parse_yo_arch_with(arch: &str, composite: Option<BucketMode>) -> io::Result<DetectedArch> {
    if !arch.starts_with("ModelType=SFNNWithoutPsqt;") {
        return invalid_data(format!(
            "unsupported YaneuraOu architecture (expected ModelType=SFNNWithoutPsqt): `{arch}`"
        ));
    }

    // `Features=<name>(Friend)[<in>-><ft>x2]` を 1 トークンとして切り出し、その内部から
    // name / <in> / <ft> を取る。arch 全体を跨いだ `between` で最初の `(Friend)[` 等を
    // 拾うと、先行 decoy token (`X=(Friend)[<expected>->...]`) で cross-check を
    // すり抜けられるため、必ず選択した Features トークンに anchor する。
    let features = between(arch, "Features=", ",Network=").ok_or_else(|| {
        invalid_data_err(format!(
            "architecture has no `Features=...,Network=` section: `{arch}`"
        ))
    })?;
    let (feature_name, dims) = features.split_once("(Friend)[").ok_or_else(|| {
        invalid_data_err(format!("Features token has no `(Friend)[`: `{features}`"))
    })?;
    let feature = YO_FEATURES
        .iter()
        .find(|f| f.yo_name == feature_name)
        .ok_or_else(|| invalid_data_err(format!("unknown YaneuraOu feature `{feature_name}`")))?;

    let (input_str, ft_rest) = dims
        .split_once("->")
        .ok_or_else(|| invalid_data_err(format!("Features token has no `<in>->`: `{features}`")))?;
    let input_size = parse_usize(input_str)?;
    let expected_input = feature.feature_set.spec().ft_in();
    if input_size != expected_input {
        return invalid_data(format!(
            "Features input dimension {input_size} disagrees with feature {} (expected {expected_input})",
            feature.yo_name
        ));
    }
    let ft_out = ft_rest
        .split_once("x2")
        .map(|(ft, _)| ft)
        .ok_or_else(|| invalid_data_err(format!("Features token has no `<ft>x2`: `{features}`")))
        .and_then(parse_usize)?;

    // Network 節も Features より後ろに anchor して切り出す。
    let network_part = arch
        .split_once(",Network=")
        .map(|(_, rest)| rest)
        .ok_or_else(|| {
            invalid_data_err(format!("architecture has no `,Network=` token: `{arch}`"))
        })?;
    let network = network_part
        .split_once('{')
        .map(|(n, _)| n)
        .ok_or_else(|| invalid_data_err(format!("Network token has no `{{`: `{network_part}`")))?;
    let num_buckets = between(network_part, "LayerStack=", "}")
        .ok_or_else(|| {
            invalid_data_err(format!(
                "architecture has no `LayerStack=<n>}}` token: `{arch}`"
            ))
        })
        .and_then(parse_usize)?;
    let head = LayerStackHead::from_arch(arch)?;
    let (l1_out, l2_out, suffix) = parse_network_dims(network, feature, ft_out, head)?;
    // Threat (profile / 幅) は `Threat=` / `ThreatProfile=` / `ThreatWidth=` token から復元する。
    let spec = feature_spec_from_arch(feature.feature_set, arch, ft_out)?;
    let layout = match composite {
        None => legacy_layout(network, &suffix)?,
        Some(mode) => composite_layout(network, &suffix, mode)?,
    };

    // 外部ファイル由来の arch 由来次元を、壊れた値 (0 次元 / 巨大値 → overflow・過大
    // allocation) の前に弾く健全性ガード (net_to_yo と対称)。LayerStack 数は構造名の
    // token が示す数と一致しなければ自己矛盾として reject する。
    // ft-by-ft の Features は評価 net 本体の FT 幅 (nominal) を示し、ファイルの FT は
    // router の `R` 列を足した物理幅で、SIMD の整列条件はその物理幅に掛かる。
    let physical_ft_out = ft_out + ft_by_ft_columns(composite);
    if ft_out == 0
        || ft_out > MAX_FT_OUT
        || physical_ft_out > MAX_FT_OUT
        || !physical_ft_out.is_multiple_of(32)
    {
        return invalid_data(format!(
            "unsupported FT output dimension {physical_ft_out} (expected a positive multiple of 32 up to {MAX_FT_OUT})"
        ));
    }
    if l2_out == 0 || l2_out > MAX_HIDDEN_DIM {
        return invalid_data(format!(
            "unsupported L2 output dimension {l2_out} (expected 1..={MAX_HIDDEN_DIM})"
        ));
    }
    head.validate_dimensions(l1_out, l2_out)?;
    let l2_in = head.l2_inputs(l1_out);
    if l2_in == 0 || l2_in > MAX_HIDDEN_DIM {
        return invalid_data(format!(
            "unsupported L1 output dimension {l1_out} (L2 input {l2_in} must be 1..={MAX_HIDDEN_DIM})"
        ));
    }
    // 評価 net 本体の FT に別の router 列を足す ft-by-ft は、Threat / DenseConcat とは併用できない
    // (net_to_yo / tatara の YaneuraOu 出力と対称)。
    if ft_by_ft_columns(composite) != 0
        && (spec.threat_profile().is_some() || head == LayerStackHead::DenseConcat)
    {
        return invalid_data(
            "routerft<R>ft<R> cannot be combined with Threat or the DenseConcat head",
        );
    }
    if num_buckets != layout.stack_count() {
        return invalid_data(format!(
            "LayerStack count {num_buckets} disagrees with Network `{network}` (expected {})",
            layout.stack_count()
        ));
    }

    Ok(DetectedArch {
        feature_set: feature.feature_set,
        spec,
        head,
        ft_out,
        l1_out,
        l2_out,
        num_buckets,
        layout,
    })
}

/// `routerft<R>ft<R>` の評価ファイルが nominal の FT 幅に足して持つ列数 `R`。
fn ft_by_ft_columns(composite: Option<BucketMode>) -> usize {
    match composite.and_then(|mode| mode.router) {
        Some(RouterSubMode::FtByFt { r }) => r as usize,
        _ => 0,
    }
}

/// 構造名の bucket token (`suffix`、小文字) を legacy の 3 種 (none / `k3k3` / `progress<N>`)
/// として解釈する。
fn legacy_layout(network: &str, suffix: &str) -> io::Result<LayerStackLayout> {
    match suffix {
        "" => Ok(LayerStackLayout::Single),
        "k3k3" => Ok(LayerStackLayout::King3x3),
        token if token.starts_with("progress") && !token.contains('_') => {
            let buckets = parse_usize(&token["progress".len()..])?;
            if buckets == 0 {
                return invalid_data(format!(
                    "Network `{network}` has a zero progress bucket count"
                ));
            }
            Ok(LayerStackLayout::Progress(buckets))
        }
        _ => invalid_data(format!(
            "unsupported Network structure `{network}` (supported layer stack tokens are none, k3k3, or a single progress<N>; pass --bucket-mode for composite tokens)"
        )),
    }
}

/// 構造名の bucket token (`suffix`、小文字) が `--bucket-mode` と同じ合成 bucket を表すことを
/// 確認する。
fn composite_layout(network: &str, suffix: &str, mode: BucketMode) -> io::Result<LayerStackLayout> {
    let named = if suffix.is_empty() {
        BucketMode::NONE
    } else {
        BucketMode::parse(suffix).map_err(|error| {
            invalid_data_err(format!(
                "Network `{network}` has an unsupported bucket token `{suffix}`: {error}"
            ))
        })?
    };
    if named.canonical_token() != mode.canonical_token() {
        return invalid_data(format!(
            "Network `{network}` has bucket token `{}`, which disagrees with --bucket-mode `{}`",
            named.canonical_token(),
            mode.canonical_token()
        ));
    }
    Ok(LayerStackLayout::Composite(mode))
}

/// Network 構造名から L1/L2 出力次元と bucket token (小文字、無ければ空) を復元する。既定
/// `SFNN-1536`(-V2) は `HalfKA_hm2`/1536 専用で 16/32・`k3k3`、それ以外は生成器同形の
/// `SFNN_<GEN_KEY>_<ft>_<h1>_<h2>[_<bucket token>...]` から `l1_out = h1 + 1`, `l2_out = h2` を取る。
/// `nnue_arch_gen.py` は生成名を大文字化する (`arch.upper()`) ため、実 YaneuraOu net
/// の構造名は大文字だが、大小どちらの綴りも受理する。
/// `feature`/`ft_out` は Features トークンとの整合を照合するために受け取る。
fn parse_network_dims(
    network: &str,
    feature: &YoFeature,
    ft_out: usize,
    head: LayerStackHead,
) -> io::Result<(usize, usize, String)> {
    // 生成名の casing は環境差があるため大文字に正規化して照合する
    // (数字・アンダースコアは大文字化の影響を受けない)。
    let net_upper = network.to_ascii_uppercase();
    if net_upper == "SFNN-1536" || net_upper == "SFNN-1536-V2" {
        if head != LayerStackHead::SplitSkip {
            return invalid_data(format!(
                "Network `{network}` is the SplitSkip baseline but the architecture has Head=DenseConcat"
            ));
        }
        if feature.feature_set != FeatureSet::HalfKaHmMerged || ft_out != 1536 {
            return invalid_data(format!(
                "Network `{network}` is HalfKA_hm2/1536 only, but Features declares {}(ft_out={ft_out})",
                feature.yo_name
            ));
        }
        return Ok((16, 32, "k3k3".to_string()));
    }
    let body = net_upper.strip_prefix("SFNN_").ok_or_else(|| {
        invalid_data_err(format!(
            "unsupported Network structure `{network}` (expected SFNN-1536 or SFNN_<key>_<ft>_<h1>_<h2>[_<bucket token>])"
        ))
    })?;
    let parts: Vec<&str> = body.split('_').collect();
    if parts.len() < 4 || parts[0] != feature.gen_key.to_ascii_uppercase() {
        return invalid_data(format!(
            "Network structure `{network}` does not match feature `{}`",
            feature.gen_key
        ));
    }
    let name_ft = parse_usize(parts[1])?;
    if name_ft != ft_out {
        return invalid_data(format!(
            "Network `{network}` FT dimension {name_ft} disagrees with Features FT dimension {ft_out}"
        ));
    }
    let h1 = parse_usize(parts[2])?;
    let h2 = parse_usize(parts[3])?;
    // `l1_out = h1 + 1` / `l2_in = (l1_out-1)*2` を導出する前に h1/h2 を上限で弾く。
    // 後段のガードだけだと巨大 h1 で `h1 + 1` や `*2` が overflow/wrap して境界検査を
    // すり抜け得るため、算術の前に直接 bound する。
    if h1 > MAX_HIDDEN_DIM || h2 > MAX_HIDDEN_DIM {
        return invalid_data(format!(
            "Network `{network}` hidden dimensions out of range (h1={h1}, h2={h2}, max {MAX_HIDDEN_DIM})"
        ));
    }
    let suffix = parts[4..].join("_").to_ascii_lowercase();
    // SplitSkip の H1 は近道専用の 1 出力を除いた値。DenseConcat は fc_0 の出力数そのもの。
    let l1_out = match head {
        LayerStackHead::SplitSkip => h1 + 1,
        LayerStackHead::DenseConcat => h1,
    };
    Ok((l1_out, h2, suffix))
}

fn between<'a>(haystack: &'a str, start: &str, end: &str) -> Option<&'a str> {
    let after = haystack.split_once(start)?.1;
    Some(after.split_once(end)?.0)
}

fn parse_usize(value: &str) -> io::Result<usize> {
    value
        .parse::<usize>()
        .map_err(|error| invalid_data_err(format!("expected integer, got `{value}`: {error}")))
}

/// FT hash 直後の tensor 本体 (FT bias/weight LEB128、`--bucket-mode` の progress / router
/// block、各 bucket の fc hash + L1/L2/L3 affine) を読み、逆量子化する。次元は caller が arch
/// 検出結果から渡す。
fn read_yo_tensors<R: BufRead>(
    reader: &mut R,
    detected: &DetectedArch,
    composite: Option<BucketMode>,
) -> io::Result<YoNet> {
    let DetectedArch {
        spec,
        head,
        ft_out,
        l1_out,
        l2_out,
        num_buckets,
        ..
    } = *detected;
    // FT の i16 部分は base 特徴量だけ。Threat 行は直後に別 block (raw i8) として続く。
    let ft_in = spec.base_ft_in();
    let router_columns = ft_by_ft_columns(composite);
    let physical_ft_out = ft_out + router_columns;
    let ft_b_i16 = read_leb128_tensor_i16(reader, Some(physical_ft_out))?;
    let ft_w_i16 = read_leb128_tensor_i16(reader, Some(ft_in * physical_ft_out))?;
    let qa = QA as f32;
    let ft_b: Vec<f32> = ft_b_i16.into_iter().map(|v| v as f32 / qa).collect();
    let ft_w: Vec<f32> = ft_w_i16.into_iter().map(|v| v as f32 / qa).collect();

    let mut weights =
        LayerStackWeights::zeroed_with_head(spec, ft_out, l1_out, l2_out, num_buckets, head);
    let mut router_ft_by_ft = None;
    if let Some(RouterSubMode::FtByFt { r }) = composite.and_then(|mode| mode.router) {
        let layout = FtByFtLayout::new((r * r) as usize, ft_out).map_err(|error| {
            invalid_data_err(format!("not a valid ft-by-ft configuration: {error}"))
        })?;
        let (normal_w, normal_b, router_w, router_b) =
            split_ft_by_ft_columns(&ft_w, &ft_b, ft_in, &layout);
        weights.ft_w = normal_w;
        weights.ft_b = normal_b;
        router_ft_by_ft = Some(
            RouterFtByFtWeights::from_parts(
                ft_in,
                layout.r,
                router_w.into_iter().map(f64::from).collect(),
                router_b.into_iter().map(f64::from).collect(),
            )
            .map_err(invalid_data_err)?,
        );
    } else {
        weights.ft_w = ft_w;
        weights.ft_b = ft_b;
        read_threat_block(reader, &spec, ft_out, &mut weights.ft_w)?;
    }

    let mut progress = None;
    let mut router = None;
    if let Some(mode) = composite {
        if mode.progress.is_some() {
            progress = Some(read_progress_block(reader)?);
        }
        if let Some(RouterSubMode::Kpabs { n }) = mode.router {
            router = Some(read_router_kpabs_block(reader, n as usize)?);
        }
    }

    let l2_in = head.l2_inputs(l1_out);
    let l3_in = head.output_inputs(l1_out, l2_out);
    for bucket in 0..num_buckets {
        expect_u32(reader, head.hash(YO_NETWORK_HASH), "LayerStack hash")?;

        let (biases, dense_weights) = read_affine(reader, ft_out, l1_out)?;
        let l1_b_start = bucket * l1_out;
        weights.l1_b[l1_b_start..l1_b_start + l1_out].copy_from_slice(&biases);
        let l1_w_start = bucket * l1_out * ft_out;
        weights.l1_w[l1_w_start..l1_w_start + dense_weights.len()].copy_from_slice(&dense_weights);

        let (biases, dense_weights) = read_affine(reader, l2_in, l2_out)?;
        let l2_b_start = bucket * l2_out;
        weights.l2_b[l2_b_start..l2_b_start + l2_out].copy_from_slice(&biases);
        let l2_w_start = bucket * l2_out * l2_in;
        weights.l2_w[l2_w_start..l2_w_start + dense_weights.len()].copy_from_slice(&dense_weights);

        let (biases, dense_weights) = read_affine(reader, l3_in, 1)?;
        weights.l3_b[bucket] = biases[0];
        let l3_w_start = bucket * l3_in;
        weights.l3_w[l3_w_start..l3_w_start + l3_in].copy_from_slice(&dense_weights);
    }

    Ok(YoNet {
        weights,
        router,
        router_ft_by_ft,
        progress,
    })
}

/// Threat block (Threat の無い net では何も読まない) を読み、`ft_w` の base 行の後ろに連結する。
/// profile id が 0 でなければ先頭に u32 LE の id があり、続く i8 重みは `[threat index][幅]` の
/// row-major (部分幅なら幅は arch の `ThreatWidth=`)。base FT と同じ `QA` で割る。
fn read_threat_block<R: Read>(
    reader: &mut R,
    spec: &FeatureSetSpec,
    ft_out: usize,
    ft_w: &mut Vec<f32>,
) -> io::Result<()> {
    let Some(profile) = spec.threat_profile() else {
        return Ok(());
    };
    if profile.profile_id() != 0 {
        expect_u32(reader, profile.profile_id(), "Threat profile id")?;
    }
    let len = spec.threat_dims() * spec.threat_width(ft_out);
    let mut bytes = vec![0_u8; len];
    reader.read_exact(&mut bytes)?;
    let qa = QA as f32;
    ft_w.extend(bytes.into_iter().map(|byte| byte as i8 as f32 / qa));
    Ok(())
}

/// `progress<N>` の進行度 block (`Progress::Parameters`: Q16.16 の bias と
/// `[SQ_NB][FE_END]` の重み) を読み、`progress.bin` と同じ並びの f64 に戻す。tatara の進行度
/// model は bias 項を持たないので、非 0 の bias は表現できず reject する。
fn read_progress_block<R: Read>(reader: &mut R) -> io::Result<Vec<f64>> {
    let hash = read_u32(reader)?;
    if hash != YO_PROGRESS_HASH {
        return invalid_data(format!(
            "progress block hash mismatch: expected {YO_PROGRESS_HASH:#010x}, got {hash:#010x} \
             (a file without an embedded progress block is read with --assume-progresskpabs)"
        ));
    }
    let bias = read_i32(reader)?;
    if bias != 0 {
        return invalid_data(format!(
            "progress block has a non-zero bias ({bias} in Q16.16), which tatara's progress \
             model cannot represent"
        ));
    }
    read_q16_block(reader, SHOGI_PROGRESS_KP_ABS_NUM_WEIGHTS)
}

/// `routerkpabs<N>` の router block (`weights_q16_[SQ_NB][FE_END][n]`、bias 無し) を読む。
fn read_router_kpabs_block<R: Read>(reader: &mut R, n: usize) -> io::Result<RouterKPAbsWeights> {
    expect_u32(reader, YO_ROUTER_KPABS_HASH, "router block hash")?;
    let w = read_q16_block(reader, SHOGI_PROGRESS_KP_ABS_NUM_WEIGHTS * n)?;
    Ok(RouterKPAbsWeights {
        num_buckets: n,
        w,
        bias: vec![0.0; n],
    })
}

fn read_q16_block<R: Read>(reader: &mut R, len: usize) -> io::Result<Vec<f64>> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push(f64::from(read_i32(reader)?) / Q16_SCALE);
    }
    Ok(out)
}

fn consume_optional_leb128_prefix<R: BufRead>(reader: &mut R) -> io::Result<()> {
    if reader.fill_buf()?.first() == Some(&YO_LEB128_PREFIX) {
        reader.consume(1);
    }
    Ok(())
}

fn read_affine<R: Read>(
    reader: &mut R,
    input_dimensions: usize,
    output_dimensions: usize,
) -> io::Result<(Vec<f32>, Vec<f32>)> {
    let bias_scale = (QA * QB) as f32;
    let mut biases = Vec::with_capacity(output_dimensions);
    for _ in 0..output_dimensions {
        biases.push(read_i32(reader)? as f32 / bias_scale);
    }

    let weight_scale = QB as f32;
    let padded_input = pad32(input_dimensions);
    let mut weights = Vec::with_capacity(output_dimensions * input_dimensions);
    let mut row = vec![0_u8; padded_input];
    for _ in 0..output_dimensions {
        reader.read_exact(&mut row)?;
        weights.extend(
            row[..input_dimensions]
                .iter()
                .map(|&value| value as i8 as f32 / weight_scale),
        );
    }
    Ok((biases, weights))
}

fn expect_u32<R: Read>(reader: &mut R, expected: u32, field: &str) -> io::Result<()> {
    let actual = read_u32(reader)?;
    if actual != expected {
        return invalid_data(format!(
            "{field} mismatch: expected {expected:#010x}, got {actual:#010x}"
        ));
    }
    Ok(())
}

fn read_u32<R: Read>(reader: &mut R) -> io::Result<u32> {
    let mut bytes = [0_u8; 4];
    reader.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_i32<R: Read>(reader: &mut R) -> io::Result<i32> {
    let mut bytes = [0_u8; 4];
    reader.read_exact(&mut bytes)?;
    Ok(i32::from_le_bytes(bytes))
}

fn reject_trailing_data<R: Read>(reader: &mut R) -> io::Result<()> {
    let mut byte = [0_u8; 1];
    if reader.read(&mut byte)? != 0 {
        return invalid_data("YaneuraOu input has trailing data after the last LayerStack");
    }
    Ok(())
}

fn invalid_input<T>(message: impl Into<String>) -> io::Result<T> {
    Err(io::Error::new(io::ErrorKind::InvalidInput, message.into()))
}

fn invalid_data<T>(message: impl Into<String>) -> io::Result<T> {
    Err(invalid_data_err(message.into()))
}

fn invalid_data_err(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use nnue_format::layerstack_weights::write_leb128_tensor_i16;

    /// YaneuraOu arch 文字列を net_to_yo と同形で組む (テスト用の期待入力)。
    fn yo_arch(feature_set: FeatureSet, ft_out: usize, l1_out: usize, l2_out: usize) -> String {
        let f = YO_FEATURES
            .iter()
            .find(|f| f.feature_set == feature_set)
            .unwrap();
        let input_size = feature_set.spec().ft_in();
        let network = if feature_set == FeatureSet::HalfKaHmMerged
            && ft_out == 1536
            && l1_out == 16
            && l2_out == 32
        {
            "SFNN-1536".to_string()
        } else {
            // 実 YaneuraOu (`nnue_arch_gen.py` の `arch.upper()`) と同じ大文字構造名。
            format!(
                "SFNN_{}_{}_{}_{}_k3k3",
                f.gen_key,
                ft_out,
                l1_out - 1,
                l2_out
            )
            .to_ascii_uppercase()
        };
        format!(
            "ModelType=SFNNWithoutPsqt;Features={}(Friend)[{input_size}->{ft_out}x2],Network={network}{{LayerStack=9}}",
            f.yo_name
        )
    }

    #[test]
    fn parse_yo_arch_recovers_feature_and_dims() {
        let configs = [
            (FeatureSet::HalfKaHmMerged, 1536_usize, 16_usize, 32_usize),
            (FeatureSet::HalfKaHmMerged, 512, 16, 32),
            (FeatureSet::HalfKaHmMerged, 1024, 7, 16),
            (FeatureSet::HalfKp, 1536, 16, 32),
            (FeatureSet::HalfKaSplit, 768, 8, 16),
            (FeatureSet::HalfKaMerged, 1536, 16, 32),
            (FeatureSet::HalfKaHmSplit, 1536, 16, 32),
        ];
        for (fs, ft_out, l1_out, l2_out) in configs {
            let a = parse_yo_arch(&yo_arch(fs, ft_out, l1_out, l2_out)).expect("parses");
            assert_eq!(a.feature_set, fs);
            assert_eq!(a.ft_out, ft_out);
            assert_eq!(a.l1_out, l1_out);
            assert_eq!(a.l2_out, l2_out);
            assert_eq!(a.num_buckets, 9);
        }
        // baseline は Network 名 `SFNN-1536` と `SFNN-1536-V2` の両綴りを受理する。
        let v2 = parse_yo_arch(
            "ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[73305->1536x2],Network=SFNN-1536-V2{LayerStack=9}",
        )
        .unwrap();
        assert_eq!(v2.feature_set, FeatureSet::HalfKaHmMerged);
        assert_eq!((v2.ft_out, v2.l1_out, v2.l2_out), (1536, 16, 32));
    }

    #[test]
    fn parse_yo_arch_accepts_generated_name_in_either_case() {
        // 実 YaneuraOu (`nnue_arch_gen.py` の `arch.upper()`) は大文字、旧 net_to_yo
        // 出力は小文字。どちらの綴りも同じ次元に解決する。
        let upper = "ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[73305->512x2],Network=SFNN_HALFKAHM2_512_15_32_K3K3{LayerStack=9}";
        let lower = "ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[73305->512x2],Network=SFNN_halfkahm2_512_15_32_k3k3{LayerStack=9}";
        for arch in [upper, lower] {
            let a = parse_yo_arch(arch).expect("parses");
            assert_eq!(a.feature_set, FeatureSet::HalfKaHmMerged);
            assert_eq!((a.ft_out, a.l1_out, a.l2_out), (512, 16, 32));
        }
    }

    #[test]
    fn parse_yo_arch_rejects_psqt_and_unknown_feature() {
        let psqt = "ModelType=SFNNWithPsqt;Features=HalfKA_hm2(Friend)[73305->1536x2],Network=SFNN-1536{LayerStack=9}";
        assert_eq!(
            parse_yo_arch(psqt).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        let unknown = "ModelType=SFNNWithoutPsqt;Features=HalfKZ9(Friend)[100->1536x2],Network=SFNN-1536{LayerStack=9}";
        assert!(
            parse_yo_arch(unknown)
                .unwrap_err()
                .to_string()
                .contains("unknown YaneuraOu feature")
        );
    }

    /// 完全な YaneuraOu ファイルバイト列を net_to_yo と同じ形式で組む。
    fn build_yo_bytes(
        w: &LayerStackWeights,
        arch: &str,
        ft_out: usize,
        l1_out: usize,
        l2_out: usize,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&YO_VERSION.to_le_bytes());
        out.extend_from_slice(&YO_TOP_HASH.to_le_bytes());
        out.extend_from_slice(&(arch.len() as u32).to_le_bytes());
        out.extend_from_slice(arch.as_bytes());
        out.extend_from_slice(&YO_FT_HASH.to_le_bytes());

        let quant_i16 = |v: f32| (v as f64 * QA as f64).round() as i16;
        let ft_b: Vec<i16> = w.ft_b.iter().map(|&v| quant_i16(v)).collect();
        write_leb128_tensor_i16(&mut out, &ft_b).unwrap();
        let ft_w: Vec<i16> = w.ft_w.iter().map(|&v| quant_i16(v)).collect();
        write_leb128_tensor_i16(&mut out, &ft_w).unwrap();

        let l2_in = (l1_out - 1) * 2;
        let num_buckets = w.num_buckets;
        for b in 0..num_buckets {
            out.extend_from_slice(&YO_NETWORK_HASH.to_le_bytes());
            encode_affine(
                &mut out,
                &w.l1_b[b * l1_out..],
                &w.l1_w[b * l1_out * ft_out..],
                ft_out,
                l1_out,
            );
            encode_affine(
                &mut out,
                &w.l2_b[b * l2_out..],
                &w.l2_w[b * l2_out * l2_in..],
                l2_in,
                l2_out,
            );
            encode_affine(&mut out, &w.l3_b[b..], &w.l3_w[b * l2_out..], l2_out, 1);
        }
        out
    }

    fn encode_affine(
        out: &mut Vec<u8>,
        biases: &[f32],
        weights: &[f32],
        input_dim: usize,
        output_dim: usize,
    ) {
        for &bias in &biases[..output_dim] {
            out.extend_from_slice(&((bias as f64 * (QA * QB) as f64).round() as i32).to_le_bytes());
        }
        let padded = pad32(input_dim);
        for o in 0..output_dim {
            for i in 0..padded {
                let byte = if i < input_dim {
                    (weights[o * input_dim + i] as f64 * QB as f64).round() as i8
                } else {
                    0
                };
                out.push(byte as u8);
            }
        }
    }

    #[test]
    fn read_yo_round_trips_weights_across_feature_sets_and_dims() {
        // 実 YaneuraOu SFNN は常に 9 bucket。FT 出力等を小さく取り全 5 feature set を
        // 高速に往復検証する。ft_out は健全性ガードの 32 の倍数制約を満たす最小値。
        let configs = [
            (FeatureSet::HalfKaHmMerged, 32_usize, 4_usize, 8_usize),
            (FeatureSet::HalfKaHmSplit, 32, 3, 8),
            (FeatureSet::HalfKp, 32, 5, 16),
            (FeatureSet::HalfKaSplit, 32, 4, 8),
            (FeatureSet::HalfKaMerged, 32, 6, 8),
        ];
        for (fs, ft_out, l1_out, l2_out) in configs {
            let spec = fs.spec();
            let mut w = LayerStackWeights::zeroed(spec, ft_out, l1_out, l2_out, KINGRANK9_BUCKETS);
            // 量子化格子上の値 (k/QA, k/QB, k/(QA*QB)) を入れて厳密復元を確認する。
            for (i, v) in w.ft_b.iter_mut().enumerate() {
                *v = ((i % 7) as i16 - 3) as f32 / QA as f32;
            }
            for (i, v) in w.ft_w.iter_mut().enumerate() {
                *v = ((i % 5) as i16 - 2) as f32 / QA as f32;
            }
            for (i, v) in w.l1_w.iter_mut().enumerate() {
                *v = ((i % 9) as i8 - 4) as f32 / QB as f32;
            }
            for (i, v) in w.l2_w.iter_mut().enumerate() {
                *v = ((i % 11) as i8 - 5) as f32 / QB as f32;
            }
            for (i, v) in w.l3_w.iter_mut().enumerate() {
                *v = ((i % 3) as i8 - 1) as f32 / QB as f32;
            }
            for (i, v) in w.l1_b.iter_mut().enumerate() {
                *v = (i as i32 - 2) as f32 / (QA * QB) as f32;
            }
            for (i, v) in w.l2_b.iter_mut().enumerate() {
                *v = (i as i32 - 3) as f32 / (QA * QB) as f32;
            }
            for (i, v) in w.l3_b.iter_mut().enumerate() {
                *v = (i as i32 - 1) as f32 / (QA * QB) as f32;
            }

            let arch = yo_arch(fs, ft_out, l1_out, l2_out);
            let bytes = build_yo_bytes(&w, &arch, ft_out, l1_out, l2_out);

            let mut reader = Cursor::new(bytes);
            let parsed = read_yo(&mut reader, YaneuraOuRouting::KingRank9).expect("read_yo");
            reject_trailing_data(&mut reader).expect("no trailing data");

            assert_eq!(parsed.ft_b, w.ft_b, "{fs:?} ft_b");
            assert_eq!(parsed.ft_w, w.ft_w, "{fs:?} ft_w");
            assert_eq!(parsed.l1_b, w.l1_b, "{fs:?} l1_b");
            assert_eq!(parsed.l1_w, w.l1_w, "{fs:?} l1_w");
            assert_eq!(parsed.l2_b, w.l2_b, "{fs:?} l2_b");
            assert_eq!(parsed.l2_w, w.l2_w, "{fs:?} l2_w");
            assert_eq!(parsed.l3_b, w.l3_b, "{fs:?} l3_b");
            assert_eq!(parsed.l3_w, w.l3_w, "{fs:?} l3_w");

            // 変換器の native 出力 (tatara .bin) が byte 一致することも確認する:
            // 元 weights と往復後 weights の save_quantised は同一バイト列になる。
            let mut direct = Vec::new();
            w.save_quantised(&mut direct, Some(nnue_format::layerstack_weights::FV_SCALE))
                .unwrap();
            let mut via = Vec::new();
            parsed
                .save_quantised(&mut via, Some(nnue_format::layerstack_weights::FV_SCALE))
                .unwrap();
            assert_eq!(direct, via, "{fs:?} save_quantised byte-identity");
        }
    }

    /// 量子化の格子に乗る値 (往復で変化しない) で重みを埋める。
    fn grid_weights(
        spec: FeatureSetSpec,
        ft_out: usize,
        l1_out: usize,
        l2_out: usize,
        head: LayerStackHead,
    ) -> LayerStackWeights {
        let mut weights = LayerStackWeights::zeroed_with_head(
            spec,
            ft_out,
            l1_out,
            l2_out,
            KINGRANK9_BUCKETS,
            head,
        );
        let mut state: u64 = 0x2545_f491_4f6c_dd1d;
        let mut fill = |values: &mut [f32], radius: i64, scale: f32| {
            for value in values {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *value = ((state % (2 * radius as u64 + 1)) as i64 - radius) as f32 / scale;
            }
        };
        let base = spec.base_ft_in() * ft_out;
        fill(&mut weights.ft_w[..base], 14, 127.0);
        fill(&mut weights.ft_w[base..], 20, 127.0);
        fill(&mut weights.ft_b, 60, 127.0);
        fill(&mut weights.l1_w, 14, 64.0);
        fill(&mut weights.l1_b, 2000, 8128.0);
        fill(&mut weights.l2_w, 30, 64.0);
        fill(&mut weights.l2_b, 2000, 8128.0);
        fill(&mut weights.l3_w, 60, 64.0);
        fill(&mut weights.l3_b, 2000, 8128.0);
        weights
    }

    fn threat_spec(width: Option<usize>) -> FeatureSetSpec {
        let mut spec = FeatureSet::HalfKaHmMerged
            .spec()
            .with_threat_profile(shogi_features::ThreatProfile::ALL[1]);
        if let Some(width) = width {
            spec = spec.with_threat_width(width);
        }
        spec
    }

    #[test]
    fn reads_threat_and_dense_concat_files_written_by_the_tatara_yaneuraou_export() {
        let cases = [
            (
                FeatureSet::HalfKaHmMerged.spec(),
                LayerStackHead::DenseConcat,
                16,
                64,
            ),
            (threat_spec(None), LayerStackHead::SplitSkip, 16, 32),
            (threat_spec(Some(34)), LayerStackHead::SplitSkip, 16, 32),
            (threat_spec(Some(34)), LayerStackHead::DenseConcat, 16, 32),
            (threat_spec(Some(32)), LayerStackHead::DenseConcat, 32, 32),
        ];
        for (spec, head, l1_out, l2_out) in cases {
            let weights = grid_weights(spec, 64, l1_out, l2_out, head);
            let mut yo = Vec::new();
            nnue_format::save_yaneuraou(&mut yo, &weights).unwrap();

            let mut reader = Cursor::new(yo);
            let parsed = read_yo(&mut reader, YaneuraOuRouting::KingRank9).expect("read_yo");
            reject_trailing_data(&mut reader).expect("no trailing data");
            assert_eq!(parsed.head, head);
            assert_eq!(parsed.feature_set, weights.feature_set);

            let scale = Some(nnue_format::layerstack_weights::FV_SCALE);
            let mut direct = Vec::new();
            weights.save_quantised(&mut direct, scale).unwrap();
            let mut via = Vec::new();
            parsed.save_quantised(&mut via, scale).unwrap();
            assert_eq!(direct, via, "{spec:?} {head:?}");
        }
    }

    #[test]
    fn head_and_threat_tokens_must_agree_with_the_hashes_and_the_network_name() {
        let weights = grid_weights(
            threat_spec(Some(34)),
            64,
            16,
            32,
            LayerStackHead::DenseConcat,
        );
        let mut yo = Vec::new();
        nnue_format::save_yaneuraou(&mut yo, &weights).unwrap();

        // top hash を SplitSkip の値に戻すと reject する。
        let mut split_hash = yo.clone();
        split_hash[4..8].copy_from_slice(&YO_TOP_HASH.to_le_bytes());
        let error = read_yo(&mut Cursor::new(split_hash), YaneuraOuRouting::KingRank9).unwrap_err();
        assert!(error.to_string().contains("top-level hash"), "got: {error}");

        // 幅が FT 幅を超える token は reject する。
        let at = yo
            .windows(14)
            .position(|window| window == b"ThreatWidth=34")
            .expect("ThreatWidth token");
        yo[at + 12..at + 14].copy_from_slice(b"66");
        let error = read_yo(&mut Cursor::new(yo), YaneuraOuRouting::KingRank9).unwrap_err();
        assert!(error.to_string().contains("ThreatWidth"), "got: {error}");
    }

    #[test]
    fn read_yo_rejects_bad_header_fields() {
        let arch = yo_arch(FeatureSet::HalfKaHmMerged, 1536, 16, 32);
        let header = |version: u32, top: u32, ft: u32, arch: &str| {
            let mut b = Vec::new();
            b.extend_from_slice(&version.to_le_bytes());
            b.extend_from_slice(&top.to_le_bytes());
            b.extend_from_slice(&(arch.len() as u32).to_le_bytes());
            b.extend_from_slice(arch.as_bytes());
            b.extend_from_slice(&ft.to_le_bytes());
            b
        };
        for (label, bytes) in [
            (
                "version",
                header(0xDEAD_BEEF, YO_TOP_HASH, YO_FT_HASH, &arch),
            ),
            (
                "top-level hash",
                header(YO_VERSION, 0xDEAD_BEEF, YO_FT_HASH, &arch),
            ),
            (
                "feature-transformer hash",
                header(YO_VERSION, YO_TOP_HASH, 0xDEAD_BEEF, &arch),
            ),
        ] {
            let error = read_yo(&mut Cursor::new(bytes), YaneuraOuRouting::KingRank9).unwrap_err();
            assert!(
                error.to_string().contains(label),
                "expected `{label}` in: {error}"
            );
        }
        // arch 不一致 (PSQT) も header 段で reject。
        let bad_arch = header(
            YO_VERSION,
            YO_TOP_HASH,
            YO_FT_HASH,
            "ModelType=SFNNWithPsqt;Features=HalfKA_hm2(Friend)[73305->1536x2],Network=SFNN-1536{LayerStack=9}",
        );
        assert_eq!(
            read_yo(&mut Cursor::new(bad_arch), YaneuraOuRouting::KingRank9)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn read_yo_rejects_corrupt_layerstack_hash_and_trailing_garbage() {
        let (fs, ft_out, l1_out, l2_out) = (FeatureSet::HalfKaHmMerged, 32, 4, 8);
        // 全ゼロ weights: 0x6333718A の出現は per-bucket network hash だけになる。
        let w = LayerStackWeights::zeroed(fs.spec(), ft_out, l1_out, l2_out, KINGRANK9_BUCKETS);
        let arch = yo_arch(fs, ft_out, l1_out, l2_out);
        let good = build_yo_bytes(&w, &arch, ft_out, l1_out, l2_out);

        // 正常入力 + 末尾ゴミ: read_yo は成功し reject_trailing_data が弾く。
        let mut trailing = good.clone();
        trailing.push(0xAB);
        let mut reader = Cursor::new(trailing);
        read_yo(&mut reader, YaneuraOuRouting::KingRank9).unwrap();
        assert_eq!(
            reject_trailing_data(&mut reader).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );

        // per-LayerStack network hash を壊すと reject。
        let mut corrupt = good;
        let needle = YO_NETWORK_HASH.to_le_bytes();
        let pos = corrupt
            .windows(4)
            .position(|w| w == needle)
            .expect("network hash present");
        corrupt[pos] ^= 0xFF;
        let error = read_yo(&mut Cursor::new(corrupt), YaneuraOuRouting::KingRank9).unwrap_err();
        assert!(
            error.to_string().contains("LayerStack hash"),
            "got: {error}"
        );
    }

    #[test]
    fn parse_yo_arch_rejects_inconsistent_or_out_of_range_dims() {
        // Network 名の FT 次元が Features の FT 次元と食い違う。
        let mismatch = "ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[73305->512x2],Network=SFNN_halfkahm2_1024_15_32_k3k3{LayerStack=9}";
        assert!(
            parse_yo_arch(mismatch)
                .unwrap_err()
                .to_string()
                .contains("disagrees")
        );
        // FT 次元が上限超過: 過大 allocation の前にガードで弾く。
        let huge = "ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[73305->32768x2],Network=SFNN_halfkahm2_32768_15_32_k3k3{LayerStack=9}";
        assert!(
            parse_yo_arch(huge)
                .unwrap_err()
                .to_string()
                .contains("FT output")
        );
        // 隠れ層 h1 が上限超過: `h1 + 1` / `(l1_out-1)*2` の overflow 前に bound で弾く
        // (usize 幅に依らず 32-bit でもパース可能な値で境界を踏む)。
        let huge_h1 = "ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[73305->1536x2],Network=SFNN_halfkahm2_1536_100000_32_k3k3{LayerStack=9}";
        assert!(
            parse_yo_arch(huge_h1)
                .unwrap_err()
                .to_string()
                .contains("hidden dimensions")
        );
        // Features の入力次元 <in> が feature の ft_in と食い違う。
        let bad_input = "ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[999->1536x2],Network=SFNN-1536{LayerStack=9}";
        assert!(
            parse_yo_arch(bad_input)
                .unwrap_err()
                .to_string()
                .contains("input dimension")
        );
        // 先行 decoy token が期待値を供給しても、Features トークンに anchor して弾く。
        let decoy = "ModelType=SFNNWithoutPsqt;X=(Friend)[73305->1536x2],Features=HalfKA_hm2(Friend)[999->1536x2],Network=SFNN-1536{LayerStack=9}";
        assert!(
            parse_yo_arch(decoy)
                .unwrap_err()
                .to_string()
                .contains("input dimension")
        );
        // 非 9 bucket (LayerStack=巨大値) は自己矛盾として reject。
        let buckets = "ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[73305->1536x2],Network=SFNN-1536{LayerStack=1000000000000}";
        assert!(
            parse_yo_arch(buckets)
                .unwrap_err()
                .to_string()
                .contains("LayerStack count")
        );
        // baseline 名なのに feature が HalfKA_hm2 でない。
        let wrong_baseline = "ModelType=SFNNWithoutPsqt;Features=HalfKP(Friend)[125388->1536x2],Network=SFNN-1536{LayerStack=9}";
        assert_eq!(
            parse_yo_arch(wrong_baseline).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn affine_reader_discards_padding_and_preserves_quantised_values() {
        let mut input = Vec::new();
        input.extend_from_slice(&(QA * QB).to_le_bytes());
        input.extend_from_slice(&(-(QA * QB)).to_le_bytes());
        input.extend_from_slice(&[1, 2, 255]);
        input.extend(std::iter::repeat_n(77, 29));
        input.extend_from_slice(&[254, 253, 252]);
        input.extend(std::iter::repeat_n(88, 29));

        let (biases, weights) = read_affine(&mut &input[..], 3, 2).unwrap();

        assert_eq!(biases, vec![1.0, -1.0]);
        assert_eq!(
            weights,
            vec![
                1.0 / 64.0,
                2.0 / 64.0,
                -1.0 / 64.0,
                -2.0 / 64.0,
                -3.0 / 64.0,
                -4.0 / 64.0
            ]
        );
    }

    #[test]
    fn optional_leb128_marker_prefix_is_consumed() {
        let mut prefixed = Cursor::new(b"_COMPRESSED_LEB128".to_vec());
        consume_optional_leb128_prefix(&mut prefixed).unwrap();
        assert_eq!(prefixed.position(), 1);

        let mut plain = Cursor::new(b"COMPRESSED_LEB128".to_vec());
        consume_optional_leb128_prefix(&mut plain).unwrap();
        assert_eq!(plain.position(), 0);
    }

    #[test]
    fn trailing_input_is_rejected() {
        let error = reject_trailing_data(&mut &b"x"[..]).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        reject_trailing_data(&mut &b""[..]).unwrap();
    }

    #[test]
    fn routing_requires_exactly_one_explicit_assertion() {
        for (kingrank9, progress) in [(false, false), (true, true)] {
            let error = routing_from_assertions(kingrank9, progress).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
            assert!(error.to_string().contains("--assume-kingrank9"));
        }
        assert_eq!(
            routing_from_assertions(true, false).unwrap(),
            YaneuraOuRouting::KingRank9
        );
        assert_eq!(
            routing_from_assertions(false, true).unwrap(),
            YaneuraOuRouting::ProgressKpAbs
        );
    }

    const PROGRESS8_ARCH: &str = "ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[73305->2304x2],Network=SFNN_HALFKAHM2_2304_15_64_PROGRESS8{LayerStack=8}";

    #[test]
    fn parse_yo_arch_detects_layer_stack_tokens() {
        let k3k3 = parse_yo_arch(&yo_arch(FeatureSet::HalfKaHmMerged, 2304, 16, 64)).unwrap();
        assert_eq!(k3k3.layout, LayerStackLayout::King3x3);
        assert_eq!(k3k3.num_buckets, 9);

        let progress = parse_yo_arch(PROGRESS8_ARCH).unwrap();
        assert_eq!(progress.layout, LayerStackLayout::Progress(8));
        assert_eq!(progress.num_buckets, 8);
        assert_eq!(
            (progress.ft_out, progress.l1_out, progress.l2_out),
            (2304, 16, 64)
        );

        let single = parse_yo_arch(
            "ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[73305->512x2],Network=SFNN_HALFKAHM2_512_15_32{LayerStack=1}",
        )
        .unwrap();
        assert_eq!(single.layout, LayerStackLayout::Single);
        assert_eq!(single.num_buckets, 1);

        let count_mismatch = PROGRESS8_ARCH.replace("{LayerStack=8}", "{LayerStack=9}");
        assert!(
            parse_yo_arch(&count_mismatch)
                .unwrap_err()
                .to_string()
                .contains("disagrees")
        );
        let combined =
            PROGRESS8_ARCH.replace("_PROGRESS8{LayerStack=8}", "_K3K3_PROGRESS8{LayerStack=72}");
        assert!(
            parse_yo_arch(&combined)
                .unwrap_err()
                .to_string()
                .contains("layer stack tokens")
        );
    }

    /// bucket ごとに異なる量子化格子上の値を入れた weights。
    fn distinct_weights(
        fs: FeatureSet,
        ft_out: usize,
        l1_out: usize,
        l2_out: usize,
        buckets: usize,
    ) -> LayerStackWeights {
        let mut w = LayerStackWeights::zeroed(fs.spec(), ft_out, l1_out, l2_out, buckets);
        for (i, v) in w.ft_w.iter_mut().enumerate() {
            *v = ((i % 5) as i16 - 2) as f32 / QA as f32;
        }
        for (i, v) in w.l1_w.iter_mut().enumerate() {
            *v = ((i % 9) as i8 - 4) as f32 / QB as f32;
        }
        for (i, v) in w.l2_w.iter_mut().enumerate() {
            *v = ((i % 11) as i8 - 5) as f32 / QB as f32;
        }
        for (i, v) in w.l3_b.iter_mut().enumerate() {
            *v = (i as i32 - 3) as f32 / (QA * QB) as f32;
        }
        w
    }

    fn assert_same_weights(parsed: &LayerStackWeights, w: &LayerStackWeights) {
        assert_eq!(parsed.num_buckets, w.num_buckets);
        assert_eq!(parsed.ft_w, w.ft_w);
        assert_eq!(parsed.l1_w, w.l1_w);
        assert_eq!(parsed.l2_w, w.l2_w);
        assert_eq!(parsed.l3_b, w.l3_b);
    }

    #[test]
    fn shared_writer_output_reads_back_for_each_progress_bucket_count() {
        for buckets in [1_usize, 8, 9, 40] {
            let w = distinct_weights(FeatureSet::HalfKaHmMerged, 32, 4, 8, buckets);
            let mut bytes = Vec::new();
            nnue_format::save_yaneuraou_with_routing(
                &mut bytes,
                &w,
                YaneuraOuRouting::ProgressKpAbs,
            )
            .unwrap();
            let mut reader = Cursor::new(bytes);
            let parsed = read_yo(&mut reader, YaneuraOuRouting::ProgressKpAbs).unwrap();
            reject_trailing_data(&mut reader).unwrap();
            assert_same_weights(&parsed, &w);
        }
    }

    #[test]
    fn k3k3_file_read_as_progress_keeps_all_nine_stacks() {
        let w = distinct_weights(FeatureSet::HalfKaHmMerged, 32, 4, 8, KINGRANK9_BUCKETS);
        let mut bytes = Vec::new();
        nnue_format::save_yaneuraou(&mut bytes, &w).unwrap();
        let mut reader = Cursor::new(bytes);
        let parsed = read_yo(&mut reader, YaneuraOuRouting::ProgressKpAbs).unwrap();
        reject_trailing_data(&mut reader).unwrap();
        assert_same_weights(&parsed, &w);
    }

    #[test]
    fn routing_assertion_must_match_layer_stack_layout() {
        use LayerStackLayout::{King3x3, Progress, Single};
        use YaneuraOuRouting::{KingRank9, ProgressKpAbs};
        check_routing(King3x3, KingRank9).unwrap();
        for layout in [Progress(8), Single] {
            assert!(
                check_routing(layout, KingRank9)
                    .unwrap_err()
                    .to_string()
                    .contains("K3K3")
            );
        }
        // 9 枠の K3K3 は progress routing の net の書き出しにも使われる。
        for layout in [King3x3, Progress(1), Progress(8), Progress(16), Single] {
            check_routing(layout, ProgressKpAbs).unwrap();
        }
    }

    #[test]
    fn read_yo_round_trips_progress_layer_stacks() {
        let (fs, ft_out, l1_out, l2_out, buckets) = (FeatureSet::HalfKaHmMerged, 32, 4, 8, 8);
        let mut w = LayerStackWeights::zeroed(fs.spec(), ft_out, l1_out, l2_out, buckets);
        for (i, v) in w.l3_b.iter_mut().enumerate() {
            *v = (i as i32 - 3) as f32 / (QA * QB) as f32;
        }
        for (i, v) in w.l1_w.iter_mut().enumerate() {
            *v = ((i % 9) as i8 - 4) as f32 / QB as f32;
        }
        let arch = "ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[73305->32x2],Network=SFNN_HALFKAHM2_32_3_8_PROGRESS8{LayerStack=8}";
        let bytes = build_yo_bytes(&w, arch, ft_out, l1_out, l2_out);

        let mut reader = Cursor::new(bytes.clone());
        let parsed = read_yo(&mut reader, YaneuraOuRouting::ProgressKpAbs).unwrap();
        reject_trailing_data(&mut reader).unwrap();
        assert_eq!(parsed.num_buckets, buckets);
        assert_eq!(parsed.l3_b, w.l3_b);
        assert_eq!(parsed.l1_w, w.l1_w);

        let error = read_yo(&mut Cursor::new(bytes), YaneuraOuRouting::KingRank9).unwrap_err();
        assert!(error.to_string().contains("K3K3"), "got: {error}");
    }

    fn mode(token: &str) -> BucketMode {
        BucketMode::parse(token).unwrap()
    }

    fn read_composite(bytes: Vec<u8>, token: &str) -> io::Result<YoNet> {
        let mut reader = Cursor::new(bytes);
        let net = read_yo_net(&mut reader, Source::Composite(mode(token)))?;
        reject_trailing_data(&mut reader)?;
        Ok(net)
    }

    #[test]
    fn kpabs_router_progress_and_shared_buckets_round_trip() {
        let token = "progress2_routerkpabs4_wsb";
        let buckets = mode(token).total_buckets() as usize;
        assert_eq!(buckets, 10);
        let w = distinct_weights(FeatureSet::HalfKaHmMerged, 32, 4, 8, buckets);
        let mut router = RouterKPAbsWeights::zeroed(4);
        for (i, v) in router.w.iter_mut().enumerate() {
            *v = ((i % 13) as i32 - 6) as f64 / 64.0;
        }
        let mut bytes = Vec::new();
        nnue_format::save_yaneuraou_with_bucket_mode(&mut bytes, &w, mode(token), Some(&router))
            .unwrap();

        let net = read_composite(bytes, token).unwrap();
        assert_same_weights(&net.weights, &w);
        let read = net.router.expect("router block");
        assert_eq!(read.num_buckets, 4);
        assert_eq!(read.w, router.w);
        assert!(read.bias.iter().all(|&b| b == 0.0));
        assert_eq!(
            net.progress.expect("progress block").len(),
            SHOGI_PROGRESS_KP_ABS_NUM_WEIGHTS
        );
        assert!(net.router_ft_by_ft.is_none());
    }

    #[test]
    fn ft_by_ft_router_is_split_out_of_the_physical_ft() {
        let token = "routerft2ft2_wsb";
        let buckets = mode(token).total_buckets() as usize;
        assert_eq!(buckets, 5);
        let (ft_out, r) = (62_usize, 2_usize);
        let layout = FtByFtLayout::new(r * r, ft_out).unwrap();
        let mut w = distinct_weights(FeatureSet::HalfKaHmMerged, ft_out, 4, 8, buckets);
        let ft_in = w.feature_set.ft_in();
        for (i, v) in w.ft_b.iter_mut().enumerate() {
            *v = ((i % 7) as i16 - 3) as f32 / QA as f32;
        }
        let router_w: Vec<f32> = (0..ft_in * r)
            .map(|i| ((i % 9) as i16 - 4) as f32 / QA as f32)
            .collect();
        let router_b: Vec<f32> = vec![3.0 / QA as f32, -2.0 / QA as f32];
        let mut bytes = Vec::new();
        nnue_format::save_yaneuraou_combined(
            &mut bytes,
            &w,
            mode(token),
            &layout,
            &router_w,
            &router_b,
        )
        .unwrap();

        let net = read_composite(bytes, token).unwrap();
        assert_same_weights(&net.weights, &w);
        assert_eq!(net.weights.ft_b, w.ft_b);
        let read = net.router_ft_by_ft.expect("ft-by-ft router");
        assert_eq!((read.ft_in(), read.r()), (ft_in, r));
        let (read_w, read_b) = read.to_f32();
        assert_eq!(read_w, router_w);
        assert_eq!(read_b, router_b);
        assert!(net.router.is_none());
    }

    #[test]
    fn plain_composite_tokens_read_without_router_blocks() {
        let token = "hand4_k3k3";
        let buckets = mode(token).total_buckets() as usize;
        let w = distinct_weights(FeatureSet::HalfKaHmMerged, 32, 4, 8, buckets);
        let mut bytes = Vec::new();
        nnue_format::save_yaneuraou_with_bucket_mode(&mut bytes, &w, mode(token), None).unwrap();
        let net = read_composite(bytes, token).unwrap();
        assert_same_weights(&net.weights, &w);
        assert!(net.router.is_none() && net.progress.is_none());
    }

    #[test]
    fn composite_token_must_match_the_network_name() {
        let w = distinct_weights(FeatureSet::HalfKaHmMerged, 32, 4, 8, 4);
        let mut bytes = Vec::new();
        nnue_format::save_yaneuraou_with_bucket_mode(&mut bytes, &w, mode("hand4"), None).unwrap();
        let error = read_composite(bytes, "hand16").err().unwrap();
        assert!(error.to_string().contains("disagrees"), "got: {error}");
    }

    #[test]
    fn progress_token_requires_the_embedded_block() {
        // `--assume-progresskpabs` 向けの書き出しには progress block が無い。
        let w = distinct_weights(FeatureSet::HalfKaHmMerged, 32, 4, 8, 4);
        let mut bytes = Vec::new();
        nnue_format::save_yaneuraou_with_routing(&mut bytes, &w, YaneuraOuRouting::ProgressKpAbs)
            .unwrap();
        let error = read_composite(bytes, "progress4").err().unwrap();
        assert!(error.to_string().contains("progress block"), "got: {error}");
    }

    #[test]
    fn legacy_routing_rejects_composite_network_names() {
        let arch = "ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[73305->32x2],Network=SFNN_HALFKAHM2_32_3_8_PROGRESS2_ROUTERKPABS4{LayerStack=8}";
        let error = parse_yo_arch(arch).unwrap_err();
        assert!(error.to_string().contains("--bucket-mode"), "got: {error}");
    }
}

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::PathBuf;

use clap::{ArgGroup, Parser};
use nnue_format::layerstack_weights::{LEGACY_NNUE_VERSION_BUCKETS9, NNUE_VERSION};
use nnue_format::{
    LayerStackWeights, YANEURAOU_LAYER_STACKS, YaneuraOuRouting, save_yaneuraou_combined,
    save_yaneuraou_with_bucket_mode, save_yaneuraou_with_routing,
};
use shogi_features::FeatureSet;
use shogi_features::bucket_mode::{BucketMode, RouterSubMode};
use shogi_features::router_ftbyft::{FtByFtLayout, RouterFtByFtWeights};
use shogi_features::router_kpabs::RouterKPAbsWeights;

/// 変換対象の SFNN 次元上限。実在アーキは十分収まり、壊れた arch 文字列 (0 次元 /
/// 巨大値) が overflow や過大 allocation を起こす前に弾くための健全性ガード。
const MAX_FT_OUT: usize = 8192;
const MAX_HIDDEN_DIM: usize = 4096;

/// tatara `.bin` header から読み取った変換対象アーキ。
#[derive(Debug)]
struct DetectedArch {
    feature_set: FeatureSet,
    ft_out: usize,
    l1_out: usize,
    l2_out: usize,
    num_buckets: usize,
}

#[derive(Parser)]
#[command(about = "Convert a tatara LayerStack net to a YaneuraOu SFNN evaluation file")]
#[command(group(
    ArgGroup::new("routing")
        .required(true)
        .args(["assume_kingrank9", "assume_progresskpabs", "bucket_mode"])
))]
struct Args {
    /// tatara LayerStack quantised .bin
    #[arg(long)]
    input: PathBuf,
    /// YaneuraOu nn.bin
    #[arg(long)]
    output: PathBuf,
    /// Assert that the input was trained with `--bucket-mode kingrank9`.
    /// Quantised `.bin` files do not record their bucket routing mode.
    #[arg(long)]
    assume_kingrank9: bool,
    /// Assert that the input was trained with `--bucket-mode progresskpabs` (1-9 buckets).
    /// The output names the network `..._PROGRESS<N>` with one LayerStack per bucket,
    /// and YaneuraOu reads the progress coefficients from `progress.bin` next to `nn.bin`.
    /// A single-bucket net is written without the suffix and needs no `progress.bin`.
    #[arg(long)]
    assume_progresskpabs: bool,
    /// Composite bucket token string the input was trained with
    /// (`--bucket-mode` of `nnue-train`, e.g. `progress8`, `hand64z_k9k9_progress4`,
    /// `routerkpabs16`, `routerft4ft4`). The number of LayerStacks is taken from the token and must
    /// match the input. The output embeds the progress block of a `progress<N>` token itself and
    /// names the network after the token. A router component additionally needs `--router` /
    /// `--router-ft-by-ft`.
    #[arg(long, value_name = "TOKENS")]
    bucket_mode: Option<String>,
    /// Router weights for a `routerkpabs<N>` bucket token. Accepts a
    /// `RouterKPAbs::save_to_bin` weights-only file or a `{net_id}-{sb}.router.ckpt` sidecar
    /// (trailing optimizer state is ignored). The quantised `.bin` never stores router weights, so
    /// a run trained with a router must carry its sidecar through this tool explicitly.
    #[arg(long, requires = "bucket_mode")]
    router: Option<PathBuf>,
    /// Router weights for a `routerft<R>ft<R>` bucket token. They are merged into the eval net's
    /// own Feature Transformer at this point (training keeps them separate), so the output has a
    /// physical FT width of `ft_out + R`. Accepts a `RouterFtByFtWeights::write_to` file or a
    /// `{net_id}-{sb}.router-ftbyft.ckpt` sidecar (trailing optimizer state is ignored).
    #[arg(long, requires = "bucket_mode")]
    router_ft_by_ft: Option<PathBuf>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    if args.input == args.output {
        return Err("input and output must be different paths".into());
    }
    match args.bucket_mode.as_deref() {
        Some(token) => convert_with_bucket_mode(&args, token),
        None => {
            let routing =
                routing_from_assertions(args.assume_kingrank9, args.assume_progresskpabs)?;

            let detect_input = File::open(&args.input)?;
            let arch = detect_arch(&mut BufReader::new(detect_input), routing)?;

            let input = File::open(&args.input)?;
            let mut reader = BufReader::new(input);
            let weights = LayerStackWeights::load_quantised(
                &mut reader,
                arch.feature_set.spec(),
                arch.ft_out,
                arch.l1_out,
                arch.l2_out,
                arch.num_buckets,
            )?;
            reject_trailing_data(&mut reader)?;

            let output = File::create(&args.output)?;
            let mut writer = BufWriter::new(output);
            save_yaneuraou_with_routing(&mut writer, &weights, routing)?;
            writer.flush()?;
            Ok(())
        }
    }
}

/// 合成 bucket token (`--bucket-mode`) 指定の変換。router 成分は token の種類に対応する
/// `--router` / `--router-ft-by-ft` の重みを要求し、無い成分への指定は reject する。
fn convert_with_bucket_mode(args: &Args, token: &str) -> Result<(), Box<dyn std::error::Error>> {
    let mode = BucketMode::parse(token)
        .map_err(|error| format!("--bucket-mode {token:?} is invalid: {error}"))?;
    let expected_buckets = mode.total_buckets() as usize;
    let router_kind = mode.router;
    match (
        router_kind,
        args.router.is_some(),
        args.router_ft_by_ft.is_some(),
    ) {
        (None, false, false)
        | (Some(RouterSubMode::Kpabs { .. }), true, false)
        | (Some(RouterSubMode::FtByFt { .. }), false, true) => {}
        (None, _, _) => {
            return Err(
                "--router / --router-ft-by-ft need a router component in --bucket-mode \
                 (routerkpabs<N> or routerft<R>ft<R>)"
                    .into(),
            );
        }
        (Some(RouterSubMode::Kpabs { .. }), _, _) => {
            return Err(
                "--bucket-mode with routerkpabs<N> requires --router (and not \
                        --router-ft-by-ft)"
                    .into(),
            );
        }
        (Some(RouterSubMode::FtByFt { .. }), _, _) => {
            return Err(
                "--bucket-mode with routerft<R>ft<R> requires --router-ft-by-ft (and \
                        not --router)"
                    .into(),
            );
        }
    }
    let router = args
        .router
        .as_ref()
        .map(|path| -> io::Result<RouterKPAbsWeights> {
            RouterKPAbsWeights::read_from(&mut File::open(path)?)
        })
        .transpose()
        .map_err(|error| format!("failed to load --router: {error}"))?;
    let router_ft_by_ft = args
        .router_ft_by_ft
        .as_ref()
        .map(|path| -> io::Result<RouterFtByFtWeights> {
            RouterFtByFtWeights::read_from(&mut File::open(path)?)
        })
        .transpose()
        .map_err(|error| format!("failed to load --router-ft-by-ft: {error}"))?;

    let detect_input = File::open(&args.input)?;
    let arch = detect_arch_with(
        &mut BufReader::new(detect_input),
        |num_buckets| {
            if num_buckets == expected_buckets {
                Ok(())
            } else {
                invalid_input(format!(
                    "--bucket-mode {token} has {expected_buckets} LayerStacks, but the input has \
                     {num_buckets} buckets"
                ))
            }
        },
        // ft-by-ft は物理 FT 幅 `ft_out + R` の側を alignment 検査する (下記)。
        router_ft_by_ft.is_none(),
    )?;

    let ft_by_ft_layout = router_ft_by_ft
        .as_ref()
        .map(
            |weights| -> Result<FtByFtLayout, Box<dyn std::error::Error>> {
                let layout = FtByFtLayout::new(arch.num_buckets, arch.ft_out).map_err(|error| {
                    format!(
                        "input .bin's (buckets={}, ft-out={}) is not a valid ft-by-ft \
                     configuration: {error}",
                        arch.num_buckets, arch.ft_out
                    )
                })?;
                if layout.accum_out == 0
                    || layout.accum_out > MAX_FT_OUT
                    || !layout.accum_out.is_multiple_of(32)
                {
                    return Err(format!(
                        "unsupported ft-by-ft physical FT width {} = ft_out ({}) + R ({}) \
                     (expected a positive multiple of 32 up to {MAX_FT_OUT})",
                        layout.accum_out, arch.ft_out, layout.r
                    )
                    .into());
                }
                if weights.r() != layout.r {
                    return Err(format!(
                        "--router-ft-by-ft weights have R={} but the input .bin implies R={}",
                        weights.r(),
                        layout.r
                    )
                    .into());
                }
                if weights.ft_in() != arch.feature_set.spec().ft_in() {
                    return Err(format!(
                        "--router-ft-by-ft weights have ft_in={} but the input .bin's feature set \
                     has ft_in={}",
                        weights.ft_in(),
                        arch.feature_set.spec().ft_in()
                    )
                    .into());
                }
                Ok(layout)
            },
        )
        .transpose()?;

    let input = File::open(&args.input)?;
    let mut reader = BufReader::new(input);
    let weights = LayerStackWeights::load_quantised(
        &mut reader,
        arch.feature_set.spec(),
        arch.ft_out,
        arch.l1_out,
        arch.l2_out,
        arch.num_buckets,
    )?;
    reject_trailing_data(&mut reader)?;

    let output = File::create(&args.output)?;
    let mut writer = BufWriter::new(output);
    match (router_ft_by_ft, ft_by_ft_layout) {
        (Some(router_weights), Some(layout)) => {
            let (router_w, router_b) = router_weights.to_f32();
            save_yaneuraou_combined(&mut writer, &weights, mode, &layout, &router_w, &router_b)?;
        }
        _ => save_yaneuraou_with_bucket_mode(&mut writer, &weights, mode, router.as_ref())?,
    }
    writer.flush()?;
    Ok(())
}

fn routing_from_assertions(
    assume_kingrank9: bool,
    assume_progresskpabs: bool,
) -> io::Result<YaneuraOuRouting> {
    match (assume_kingrank9, assume_progresskpabs) {
        (true, false) => Ok(YaneuraOuRouting::KingRank9),
        (false, true) => Ok(YaneuraOuRouting::ProgressKpAbs),
        _ => invalid_input(
            "tatara .bin files do not record bucket routing; pass exactly one of --assume-kingrank9 or --assume-progresskpabs after confirming the --bucket-mode the net was trained with",
        ),
    }
}

/// `.bin` header (version + network_hash + arch_str + num_buckets) を読み、変換
/// 可能な SFNN アーキかを判定する。PSQT / threat / effect bucket / routing と合わない
/// bucket 数 / 未知 feature は YaneuraOu SFNN に受け皿が無いため明示的に reject する。
fn detect_arch<R: Read>(reader: &mut R, routing: YaneuraOuRouting) -> io::Result<DetectedArch> {
    detect_arch_with(
        reader,
        |num_buckets| match routing {
            YaneuraOuRouting::KingRank9 if num_buckets != YANEURAOU_LAYER_STACKS => {
                invalid_input(format!(
                    "YaneuraOu SFNN requires {YANEURAOU_LAYER_STACKS} LayerStacks (KingRank9), but the input has {num_buckets} buckets"
                ))
            }
            YaneuraOuRouting::ProgressKpAbs if num_buckets == 0 => {
                invalid_input("progress kp abs routing needs at least 1 LayerStack")
            }
            _ => Ok(()),
        },
        true,
    )
}

/// [`detect_arch`] の本体。`check_buckets` が header の LayerStack 数を検証する。
/// `check_ft_alignment` が `false` のときは FT 出力次元の 32 の倍数検査を caller に委ねる
/// (ft-by-ft は物理 FT 幅 `ft_out + R` の側を検査する)。
fn detect_arch_with<R: Read>(
    reader: &mut R,
    check_buckets: impl FnOnce(usize) -> io::Result<()>,
    check_ft_alignment: bool,
) -> io::Result<DetectedArch> {
    let version = read_u32(reader)?;
    if version != NNUE_VERSION && version != LEGACY_NNUE_VERSION_BUCKETS9 {
        return invalid_input(format!(
            "unknown tatara NNUE version: {version:#x} (expected {NNUE_VERSION:#x} or legacy {LEGACY_NNUE_VERSION_BUCKETS9:#x})"
        ));
    }
    let _network_hash = read_u32(reader)?;

    let arch_len = read_u32(reader)? as usize;
    if arch_len == 0 || arch_len > 16_384 {
        return invalid_input(format!("invalid arch string length: {arch_len}"));
    }
    let mut arch_bytes = vec![0_u8; arch_len];
    reader.read_exact(&mut arch_bytes)?;
    let arch_str = std::str::from_utf8(&arch_bytes)
        .map_err(|error| invalid_input_err(format!("arch string is not UTF-8: {error}")))?;
    let mut arch = parse_arch_str(arch_str)?;

    // num_buckets は現行 version のみ header に持ち、legacy は暗黙 9。
    let num_buckets = if version == LEGACY_NNUE_VERSION_BUCKETS9 {
        YANEURAOU_LAYER_STACKS
    } else {
        read_u32(reader)? as usize
    };
    if num_buckets == 0 {
        return invalid_input("unsupported LayerStack count 0 (expected at least 1)");
    }
    check_buckets(num_buckets)?;

    // YaneuraOu は kTransformedFeatureDimensions % kMaxSimdWidth(32) == 0 を要求する。
    if check_ft_alignment && !arch.ft_out.is_multiple_of(32) {
        return invalid_input(format!(
            "unsupported FT output dimension {} (expected a positive multiple of 32 up to {MAX_FT_OUT})",
            arch.ft_out
        ));
    }
    arch.num_buckets = num_buckets;
    Ok(arch)
}

/// tatara `build_arch_str` が生成する arch 文字列から feature set と隠れ層次元を
/// 取り出す。書式は
/// `Features=<name>(Friend)[<in>-><ft>x2],...,Network=AffineTransform[1<-<l2_out>](...
/// SqrClippedReLU[<l2_in>](AffineTransform[<l1_out>-<ft*2>]...`。
fn parse_arch_str(arch_str: &str) -> io::Result<DetectedArch> {
    if nnue_format::LayerStackHead::from_arch(arch_str)? == nnue_format::LayerStackHead::DenseConcat
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "DenseConcat cannot be converted to YaneuraOu SFNN",
        ));
    }
    for unsupported in ["PSQT=", "Threat=", "EffectBucket=", "ls_bucket="] {
        if arch_str.contains(unsupported) {
            let token = unsupported.trim_end_matches('=');
            return invalid_input(format!(
                "{token} models are not representable in YaneuraOu SFNN and cannot be converted"
            ));
        }
    }

    let features = between(arch_str, "Features=", "(Friend)[").ok_or_else(|| {
        invalid_input_err("arch string has no `Features=<name>(Friend)[` token".to_string())
    })?;
    let feature_set = FeatureSet::ALL
        .into_iter()
        .find(|fs| fs.spec().arch_feature_name() == features)
        .ok_or_else(|| invalid_input_err(format!("unknown feature set `{features}`")))?;

    let ft_out = between(arch_str, "->", "x2")
        .ok_or_else(|| invalid_input_err("arch string has no `-><ft>x2` token".to_string()))
        .and_then(parse_usize)?;
    if ft_out == 0 || ft_out > MAX_FT_OUT {
        return invalid_input(format!(
            "unsupported FT output dimension {ft_out} (expected a positive multiple of 32 up to {MAX_FT_OUT})"
        ));
    }

    let l2_out = between(arch_str, "AffineTransform[1<-", "]")
        .ok_or_else(|| invalid_input_err("arch string has no output affine token".to_string()))
        .and_then(parse_usize)?;
    if l2_out == 0 || l2_out > MAX_HIDDEN_DIM {
        return invalid_input(format!(
            "unsupported L2 output dimension {l2_out} (expected 1..={MAX_HIDDEN_DIM})"
        ));
    }

    let l2_in = between(arch_str, "SqrClippedReLU[", "]")
        .ok_or_else(|| invalid_input_err("arch string has no SqrClippedReLU token".to_string()))
        .and_then(parse_usize)?;
    if l2_in == 0 || l2_in % 2 != 0 || l2_in > MAX_HIDDEN_DIM {
        return invalid_input(format!(
            "unsupported L2 input dimension {l2_in} (expected a positive even value up to {MAX_HIDDEN_DIM})"
        ));
    }
    // L1 出力のうち skip 1 dim を除いた `l1_out - 1` を 2 乗連結して L2 入力にする
    // ため、`l2_in = (l1_out - 1) * 2`。
    let l1_out = l2_in / 2 + 1;

    Ok(DetectedArch {
        feature_set,
        ft_out,
        l1_out,
        l2_out,
        num_buckets: YANEURAOU_LAYER_STACKS,
    })
}

fn between<'a>(haystack: &'a str, start: &str, end: &str) -> Option<&'a str> {
    let after = haystack.split_once(start)?.1;
    Some(after.split_once(end)?.0)
}

fn parse_usize(value: &str) -> io::Result<usize> {
    value
        .parse::<usize>()
        .map_err(|error| invalid_input_err(format!("expected integer, got `{value}`: {error}")))
}

fn reject_trailing_data<R: Read>(reader: &mut R) -> io::Result<()> {
    let mut byte = [0_u8; 1];
    if reader.read(&mut byte)? != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "tatara input has trailing data after the last LayerStack",
        ));
    }
    Ok(())
}

fn invalid_input<T>(message: impl Into<String>) -> io::Result<T> {
    Err(invalid_input_err(message.into()))
}

fn invalid_input_err(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn read_u32<R: Read>(reader: &mut R) -> io::Result<u32> {
    let mut bytes = [0_u8; 4];
    reader.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nnue_format::layerstack_weights::build_arch_str;

    fn detected(
        feature_set: FeatureSet,
        ft_out: usize,
        l1_out: usize,
        l2_out: usize,
    ) -> DetectedArch {
        DetectedArch {
            feature_set,
            ft_out,
            l1_out,
            l2_out,
            num_buckets: YANEURAOU_LAYER_STACKS,
        }
    }

    #[test]
    fn parse_arch_str_roundtrips_build_arch_str_over_dims_and_features() {
        let configs = [
            (FeatureSet::HalfKaHmMerged, 1536_usize, 16_usize, 32_usize),
            (FeatureSet::HalfKaHmMerged, 512, 16, 32),
            (FeatureSet::HalfKaHmMerged, 1024, 8, 16),
            (FeatureSet::HalfKp, 1536, 16, 32),
            (FeatureSet::HalfKaSplit, 768, 16, 32),
            (FeatureSet::HalfKaMerged, 1536, 16, 32),
            (FeatureSet::HalfKaHmSplit, 1536, 16, 32),
        ];
        for (fs, ft_out, l1_out, l2_out) in configs {
            let spec = fs.spec();
            let l2_in = (l1_out - 1) * 2;
            let arch_str = build_arch_str(
                spec.arch_feature_name(),
                spec.ft_in(),
                ft_out,
                l1_out,
                l2_in,
                l2_out,
                Some(28),
                None,
                None,
                None,
            );
            let parsed = parse_arch_str(&arch_str).expect("parses");
            assert_eq!(parsed.feature_set, fs);
            assert_eq!(parsed.ft_out, ft_out);
            assert_eq!(parsed.l1_out, l1_out);
            assert_eq!(parsed.l2_out, l2_out);
        }
    }

    #[test]
    fn parse_arch_str_rejects_psqt_threat_effect() {
        use nnue_format::layerstack_weights::{EffectBucketArch, ThreatArch};

        let name = FeatureSet::HalfKaHmMerged.spec().arch_feature_name();
        let cases = [
            ("PSQT", Some(9), None, None),
            (
                "Threat",
                None,
                Some(ThreatArch {
                    dims: 128,
                    profile_id: 0,
                }),
                None,
            ),
            (
                "EffectBucket",
                None,
                None,
                Some(EffectBucketArch {
                    nb: 4,
                    king_bucketed: false,
                }),
            ),
        ];
        for (token, psqt, threat, effect) in cases {
            let arch_str = build_arch_str(
                name,
                73305,
                1536,
                16,
                30,
                32,
                Some(28),
                psqt,
                threat,
                effect,
            );
            let error = parse_arch_str(&arch_str).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
            assert!(
                error.to_string().contains(token),
                "expected {token} in error, got: {error}"
            );
        }
    }

    #[test]
    fn parse_arch_str_rejects_degenerate_dimensions() {
        let good = build_arch_str(
            FeatureSet::HalfKaHmMerged.spec().arch_feature_name(),
            73305,
            1536,
            16,
            30,
            32,
            Some(28),
            None,
            None,
            None,
        );
        // ft_out = 0 / ft_out が上限超過 (32 の倍数だが MAX_FT_OUT 超) / l2_out = 0。
        for (bad, needle) in [
            (good.replace("->1536x2", "->0x2"), "FT output"),
            (good.replace("->1536x2", "->32768x2"), "FT output"),
            (
                good.replace("AffineTransform[1<-32]", "AffineTransform[1<-0]"),
                "L2 output",
            ),
        ] {
            let error = parse_arch_str(&bad).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
            assert!(error.to_string().contains(needle), "got: {error}");
        }
    }

    fn header_bytes(version: u32, arch_str: &str, num_buckets: Option<u32>) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&version.to_le_bytes());
        bytes.extend_from_slice(&0_u32.to_le_bytes()); // network_hash (detect は無視)
        bytes.extend_from_slice(&(arch_str.len() as u32).to_le_bytes());
        bytes.extend_from_slice(arch_str.as_bytes());
        if let Some(n) = num_buckets {
            bytes.extend_from_slice(&n.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn detect_arch_rejects_non9_current_buckets_and_accepts_legacy_implicit9() {
        let arch_str = build_arch_str(
            FeatureSet::HalfKaHmMerged.spec().arch_feature_name(),
            73305,
            1536,
            16,
            30,
            32,
            Some(28),
            None,
            None,
            None,
        );

        let non9 = header_bytes(NNUE_VERSION, &arch_str, Some(4));
        let error =
            detect_arch(&mut std::io::Cursor::new(non9), YaneuraOuRouting::KingRank9).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert!(error.to_string().contains("LayerStacks"), "got: {error}");

        let legacy = header_bytes(LEGACY_NNUE_VERSION_BUCKETS9, &arch_str, None);
        let arch = detect_arch(
            &mut std::io::Cursor::new(legacy),
            YaneuraOuRouting::KingRank9,
        )
        .expect("legacy implicit 9");
        assert_eq!(arch.feature_set, FeatureSet::HalfKaHmMerged);
        assert_eq!(arch.ft_out, 1536);
        assert_eq!(arch.l1_out, 16);
        assert_eq!(arch.l2_out, 32);
    }

    #[test]
    fn trailing_input_is_rejected() {
        let error = reject_trailing_data(&mut &b"x"[..]).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        reject_trailing_data(&mut &b""[..]).unwrap();
    }

    #[test]
    fn detect_arch_accepts_progress_bucket_counts_in_range() {
        let arch_str = build_arch_str(
            FeatureSet::HalfKaHmMerged.spec().arch_feature_name(),
            73305,
            1536,
            16,
            30,
            32,
            Some(28),
            None,
            None,
            None,
        );
        for buckets in [1_u32, 8, 9, 10, 64, 20_000] {
            let bytes = header_bytes(NNUE_VERSION, &arch_str, Some(buckets));
            let arch = detect_arch(
                &mut std::io::Cursor::new(bytes),
                YaneuraOuRouting::ProgressKpAbs,
            )
            .expect("progress bucket count in range");
            assert_eq!(arch.num_buckets, buckets as usize);
        }
        for buckets in [0_u32] {
            let bytes = header_bytes(NNUE_VERSION, &arch_str, Some(buckets));
            let error = detect_arch(
                &mut std::io::Cursor::new(bytes),
                YaneuraOuRouting::ProgressKpAbs,
            )
            .unwrap_err();
            assert!(error.to_string().contains("LayerStack"), "got: {error}");
        }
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

    /// zeroed weights から合成した tatara `.bin` を返す。
    fn synthetic_bin(
        feature_set: FeatureSet,
        ft_out: usize,
        l1_out: usize,
        l2_out: usize,
        num_buckets: usize,
    ) -> Vec<u8> {
        let weights =
            LayerStackWeights::zeroed(feature_set.spec(), ft_out, l1_out, l2_out, num_buckets);
        let mut bytes = Vec::new();
        weights
            .save_quantised(&mut bytes, Some(nnue_format::layerstack_weights::FV_SCALE))
            .expect("save synthetic .bin");
        bytes
    }

    /// 合成 `.bin` を `detect_arch` → `load_quantised` → `write_yo` のフル経路に
    /// 通し、YaneuraOu 出力バイト列を返す。detect が期待アーキと一致することも確認。
    fn convert(bytes: &[u8], expect: &DetectedArch, routing: YaneuraOuRouting) -> Vec<u8> {
        let arch = detect_arch(&mut std::io::Cursor::new(bytes), routing).expect("detect");
        assert_eq!(arch.feature_set, expect.feature_set);
        assert_eq!(arch.ft_out, expect.ft_out);
        assert_eq!(arch.l1_out, expect.l1_out);
        assert_eq!(arch.l2_out, expect.l2_out);
        assert_eq!(arch.num_buckets, expect.num_buckets);

        let mut load_reader = std::io::Cursor::new(bytes);
        let weights = LayerStackWeights::load_quantised(
            &mut load_reader,
            arch.feature_set.spec(),
            arch.ft_out,
            arch.l1_out,
            arch.l2_out,
            arch.num_buckets,
        )
        .expect("load_quantised");
        reject_trailing_data(&mut load_reader).expect("no trailing data");

        let mut out = Vec::new();
        save_yaneuraou_with_routing(&mut out, &weights, routing).expect("save_yaneuraou");
        out
    }

    fn yo_arch_str(out: &[u8]) -> &str {
        let arch_len = u32::from_le_bytes(out[8..12].try_into().unwrap()) as usize;
        std::str::from_utf8(&out[12..12 + arch_len]).unwrap()
    }

    #[test]
    fn progress_pipeline_names_network_by_bucket_count() {
        let cases = [
            (
                8_usize,
                "ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[73305->256x2],Network=SFNN_HALFKAHM2_256_15_64_PROGRESS8{LayerStack=8}",
            ),
            (
                1,
                "ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[73305->256x2],Network=SFNN_HALFKAHM2_256_15_64{LayerStack=1}",
            ),
        ];
        for (buckets, expected_arch) in cases {
            let mut expect = detected(FeatureSet::HalfKaHmMerged, 256, 16, 64);
            expect.num_buckets = buckets;
            let bytes = synthetic_bin(FeatureSet::HalfKaHmMerged, 256, 16, 64, buckets);
            let out = convert(&bytes, &expect, YaneuraOuRouting::ProgressKpAbs);
            assert_eq!(yo_arch_str(&out), expected_arch);
        }
    }

    #[test]
    fn full_pipeline_produces_valid_yo_header_across_feature_sets_and_dims() {
        // 検証対象は header と affine のパディング済み次元追随なので、FT 出力は
        // 小さめ (128 の倍数) にして全 feature set を高速に網羅する。
        let configs = [
            (
                FeatureSet::HalfKaHmMerged,
                256_usize,
                16_usize,
                32_usize,
                "ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[73305->256x2],Network=SFNN_HALFKAHM2_256_15_32_K3K3{LayerStack=9}",
            ),
            (
                FeatureSet::HalfKp,
                128,
                16,
                32,
                "ModelType=SFNNWithoutPsqt;Features=HalfKP(Friend)[125388->128x2],Network=SFNN_HALFKP_128_15_32_K3K3{LayerStack=9}",
            ),
            (
                FeatureSet::HalfKaSplit,
                128,
                8,
                16,
                "ModelType=SFNNWithoutPsqt;Features=HalfKA1(Friend)[138510->128x2],Network=SFNN_HALFKA1_128_7_16_K3K3{LayerStack=9}",
            ),
            (
                FeatureSet::HalfKaMerged,
                128,
                16,
                32,
                "ModelType=SFNNWithoutPsqt;Features=HalfKA2(Friend)[131949->128x2],Network=SFNN_HALFKA2_128_15_32_K3K3{LayerStack=9}",
            ),
            (
                FeatureSet::HalfKaHmSplit,
                256,
                7,
                16,
                "ModelType=SFNNWithoutPsqt;Features=HalfKA_hm1(Friend)[76950->256x2],Network=SFNN_HALFKAHM1_256_6_16_K3K3{LayerStack=9}",
            ),
        ];
        for (fs, ft_out, l1_out, l2_out, expected_arch) in configs {
            let expect = detected(fs, ft_out, l1_out, l2_out);
            let bytes = synthetic_bin(fs, ft_out, l1_out, l2_out, YANEURAOU_LAYER_STACKS);
            let out = convert(&bytes, &expect, YaneuraOuRouting::KingRank9);

            assert_eq!(
                u32::from_le_bytes(out[0..4].try_into().unwrap()),
                0x7af3_2f16
            );
            assert_eq!(
                u32::from_le_bytes(out[4..8].try_into().unwrap()),
                0x3c20_3b32
            );
            let arch_len = u32::from_le_bytes(out[8..12].try_into().unwrap()) as usize;
            let arch_str = std::str::from_utf8(&out[12..12 + arch_len]).unwrap();
            assert_eq!(arch_str, expected_arch);
            let ft_hash_at = 12 + arch_len;
            assert_eq!(
                u32::from_le_bytes(out[ft_hash_at..ft_hash_at + 4].try_into().unwrap()),
                0x5f13_4ab8
            );
        }
    }
}

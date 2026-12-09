//! `net_from_yo --bucket-mode` が量子化 `.bin` と router / progress の sidecar を書くこと。

use std::path::PathBuf;
use std::process::Command;

use nnue_format::LayerStackWeights;
use nnue_format::sidecar::{progress_sidecar_path, router_sidecar_path};
use shogi_features::FeatureSet;
use shogi_features::bucket_mode::BucketMode;
use shogi_features::progress_kpabs::SHOGI_PROGRESS_KP_ABS_NUM_WEIGHTS;
use shogi_features::router_kpabs::RouterKPAbsWeights;

fn scratch_dir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("net_from_yo-sidecars-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn router_and_progress_sidecars_are_written_next_to_the_output() {
    let token = "progress2_routerkpabs4";
    let mode = BucketMode::parse(token).unwrap();
    let buckets = mode.total_buckets() as usize;
    let weights = LayerStackWeights::zeroed(FeatureSet::HalfKaHmMerged.spec(), 32, 4, 8, buckets);
    let mut router = RouterKPAbsWeights::zeroed(4);
    router.w[7] = 0.25;

    let dir = scratch_dir();
    let input = dir.join("nn.bin");
    let output = dir.join("net-3.bin");
    let mut bytes = Vec::new();
    nnue_format::save_yaneuraou_with_bucket_mode(&mut bytes, &weights, mode, Some(&router))
        .unwrap();
    std::fs::write(&input, bytes).unwrap();

    let status = Command::new(env!("CARGO_BIN_EXE_net_from_yo"))
        .args(["--input"])
        .arg(&input)
        .arg("--output")
        .arg(&output)
        .args(["--bucket-mode", token])
        .status()
        .unwrap();
    assert!(status.success());

    assert!(output.is_file());
    let read = RouterKPAbsWeights::read_from(
        &mut std::fs::File::open(router_sidecar_path(&output)).unwrap(),
    )
    .unwrap();
    assert_eq!(read.num_buckets, 4);
    assert_eq!(read.w[7], 0.25);
    assert_eq!(
        std::fs::metadata(progress_sidecar_path(&output))
            .unwrap()
            .len(),
        (SHOGI_PROGRESS_KP_ABS_NUM_WEIGHTS * 8) as u64
    );
}

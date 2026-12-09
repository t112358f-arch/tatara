//! 量子化 `.bin` に付随するファイルの置き場所の規則。
//!
//! 量子化 `.bin` は LayerStack の重みだけを持つ。bucket 選択に使う router の重みや
//! progress 係数は別ファイル (sidecar) に保存し、`.bin` と同じ stem・同じ directory に
//! 置く。学習 (`nnue-train`) が `{net_id}-{sb}.bin` と同時に
//! `{net_id}-{sb}.router.ckpt` などを書き出す規則と、変換 tool
//! (`net_to_yo` / `net_from_yo`)・`--init-from` がそれを探す規則を、ここで一箇所に
//! 定める。

use std::path::{Path, PathBuf};

/// `routerkpabs<N>` の router 重み (`RouterKPAbsWeights::write_to` 形式、末尾に optimizer
/// state が続いていてもよい)。
pub fn router_sidecar_path(bin: &Path) -> PathBuf {
    bin.with_extension("router.ckpt")
}

/// `routerft<R>ft<R>` の router 重み (`RouterFtByFtWeights::write_to` 形式、末尾に
/// optimizer state が続いていてもよい)。
pub fn router_ft_by_ft_sidecar_path(bin: &Path) -> PathBuf {
    bin.with_extension("router-ftbyft.ckpt")
}

/// `progress<N>` の進行度係数 (`ShogiProgressKPAbs::load_from_bin` 形式)。
pub fn progress_sidecar_path(bin: &Path) -> PathBuf {
    bin.with_extension("progress.bin")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sidecars_share_the_stem_of_the_bin() {
        let bin = Path::new("/out/net-100.bin");
        assert_eq!(
            router_sidecar_path(bin),
            Path::new("/out/net-100.router.ckpt")
        );
        assert_eq!(
            router_ft_by_ft_sidecar_path(bin),
            Path::new("/out/net-100.router-ftbyft.ckpt")
        );
        assert_eq!(
            progress_sidecar_path(bin),
            Path::new("/out/net-100.progress.bin")
        );
    }

    #[test]
    fn sidecars_of_a_bin_without_extension_append_the_suffix() {
        assert_eq!(
            router_sidecar_path(Path::new("net")),
            Path::new("net.router.ckpt")
        );
    }
}

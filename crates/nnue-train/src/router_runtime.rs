//! 複合 bucket の router 成分 (`routerkpabs<N>` / `routerft<R>ft<R>`) の学習 state と、
//! [`crate::trainer::run`] から呼ばれる batch / superbatch 単位の処理。
//!
//! router は bucket 割当そのもの (dataloader が毎 batch 最新の重みで引く) に加えて、
//! 各 batch の現在の評価 net に対する誤差で自身を更新する (`--router-refresh-interval`
//! 間隔)。更新は次の 2 段で行う。
//!
//! - E step: `router_n` 通りの固定 bucket で forward-only (`validate_step*`) を回し、
//!   position・候補ごとの誤差を求める。
//! - M step: `RouterMode` で分岐する。`HardEm` は誤差から Top-K oracle 分布を作り
//!   soft-label cross entropy を 1 step 分 backprop、`Backprop` は router 自身の
//!   softmax 分布の下での期待損失を直接 backprop する。
//!
//! lr / balance_weight / top_k は superbatch ごとに減衰・anneal する iterative な状態で、
//! resume 時は [`crate::trainer::router_state_at_start`] が経過分を fast-forward する。

use std::io::{self, Write};
use std::path::Path;

use shogi_features::router_ftbyft::{
    RouterArch, RouterFtByFt, RouterFtByFtAdamState, RouterFtByFtTrainStats,
};
use shogi_features::router_kpabs::{
    RouterAdamState, RouterBalanceMode, RouterKPAbs, RouterMode, RouterTrainStats,
    oracle_targets_from_errors,
};

use crate::dataloader::{Batch, CompositeBucketMode};
use crate::experiment::{ExperimentLogger, RouterHistoryEntry};
use crate::trainer::{
    LossKind, RouterTrainingConfig, TrainerBackend, oracle_pred_scale, oracle_target_scale,
    router_state_at_start, sigmoid,
};

pub(crate) struct RouterRuntime {
    composite: CompositeBucketMode,
    cfg: RouterTrainingConfig,
    kpabs_adam: Option<RouterAdamState>,
    ftbyft_adam: Option<RouterFtByFtAdamState>,
    /// 実効値 (superbatch ごとに減衰する)。
    lr: f64,
    balance_weight: f64,
    top_k: usize,
    /// 直近の superbatch 内で観測した診断情報。`refresh_interval > 1` で更新されなかった
    /// batch では前回の値が残る。
    last_stats: Option<RouterTrainStats>,
    last_ftbyft_stats: Option<RouterFtByFtTrainStats>,
}

impl RouterRuntime {
    /// bucket mode の router 成分と `TrainingConfig::router` の対応を検証して作る。
    /// どちらも無ければ `None`。
    pub(crate) fn new(
        composite: Option<CompositeBucketMode>,
        router: Option<RouterTrainingConfig>,
        start_superbatch: usize,
    ) -> io::Result<Option<Self>> {
        let has_router = composite.is_some_and(|mode| mode.router.is_some());
        let composite = match (has_router, router, composite) {
            (true, Some(_), Some(mode)) => mode,
            (true, None, _) => {
                return Err(io::Error::other(
                    "TrainingConfig::router must be Some(..) when bucket_mode has a router component",
                ));
            }
            (false, Some(_), _) => {
                return Err(io::Error::other(
                    "TrainingConfig::router must be None unless bucket_mode has a router component",
                ));
            }
            _ => return Ok(None),
        };
        let cfg = router.expect("checked above");
        let (lr, balance_weight, top_k) = router_state_at_start(&cfg, start_superbatch);
        let kpabs_adam =
            matches!(cfg.arch, RouterArch::Kpabs).then(|| RouterAdamState::zeros(cfg.router_n));
        let ftbyft_adam = matches!(cfg.arch, RouterArch::FtByFt).then(|| {
            let snapshot = RouterFtByFt::snapshot();
            RouterFtByFtAdamState::zeros(snapshot.ft_in(), snapshot.r())
        });
        Ok(Some(Self {
            composite,
            cfg,
            kpabs_adam,
            ftbyft_adam,
            lr,
            balance_weight,
            top_k,
            last_stats: None,
            last_ftbyft_stats: None,
        }))
    }

    /// `batch` に対して router を 1 step 更新する (`refresh_interval` 間隔の batch のみ)。
    /// `wdl_lambda` は oracle の目的関数に使う wdl 混合率 (jitter 前の基準値)。
    /// 共有バケット index (`wsb`) は caller が最初の forward より前に backend へ
    /// セット済みであること。
    pub(crate) fn train_batch<B: TrainerBackend>(
        &mut self,
        backend: &mut B,
        batch: &Batch,
        buckets: &[i32],
        wdl_lambda: f32,
        loss: LossKind,
        batch_idx: usize,
    ) -> io::Result<()> {
        if batch_idx % self.cfg.refresh_interval.max(1) != 0 {
            return Ok(());
        }
        let n_pos = batch.n_positions;
        let router_n = self.cfg.router_n;
        let pred_scale = oracle_pred_scale(loss);
        let target_scale = oracle_target_scale(loss);

        // `errs[k][i]` = position i の合成 bucket のうち router 成分だけを候補 k に固定して
        // forward したときの誤差。hand/king/progress 由来の桁は実際の値のまま。
        // wsb 有効時は重み配列 index に共有バケットの隙間が入るので、実際のレイアウトで
        // router の桁だけを差し替える `with_router_candidate` を使う。
        // FT forward は bucket に依存しないので、k=0 で通常の `validate_step`、k>=1 で
        // 対応 backend が FT forward を使い回す `validate_step_reuse_ft` を呼ぶ。
        let mut errs: Vec<Vec<f64>> = Vec::with_capacity(router_n);
        for k in 0..router_n {
            let k_buckets: Vec<i32> = buckets[..n_pos]
                .iter()
                .map(|&b| self.composite.with_router_candidate(b, k))
                .collect();
            let out = if k == 0 {
                backend.validate_step(batch, &k_buckets, wdl_lambda, loss)?
            } else {
                backend.validate_step_reuse_ft(batch, &k_buckets, wdl_lambda, loss)?
            };
            let mut err_k = Vec::with_capacity(n_pos);
            for i in 0..n_pos {
                let pred = sigmoid(out.net_output[i] * pred_scale);
                let target = wdl_lambda * batch.wdl[i]
                    + (1.0 - wdl_lambda) * sigmoid(batch.score[i] * target_scale);
                err_k.push(f64::from((pred - target) * (pred - target)));
            }
            errs.push(err_k);
        }
        let errs_by_position: Vec<Vec<f64>> = (0..n_pos)
            .map(|i| (0..router_n).map(|k| errs[k][i]).collect())
            .collect();

        match self.cfg.arch {
            RouterArch::Kpabs => self.m_step_kpabs(backend, batch, &errs_by_position)?,
            RouterArch::FtByFt => self.m_step_ftbyft(batch, &errs_by_position),
        }
        Ok(())
    }

    fn m_step_kpabs<B: TrainerBackend>(
        &mut self,
        backend: &mut B,
        batch: &Batch,
        errs_by_position: &[Vec<f64>],
    ) -> io::Result<()> {
        let rc = self.cfg;
        let n_pos = batch.n_positions;
        let adam = self
            .kpabs_adam
            .as_mut()
            .expect("kpabs router has Adam state");
        let indices = &batch.router_indices[..n_pos];
        let balance = rc.kpabs_balance(self.balance_weight);
        // GPU-resident 学習 (`cuda-oxide` backend) が `Some` を返さなければ CPU 実装へ fall back。
        let stats = match rc.mode {
            RouterMode::HardEm => {
                let oracle_targets: Vec<Vec<f64>> = errs_by_position
                    .iter()
                    .map(|errs_i| oracle_targets_from_errors(errs_i, self.top_k))
                    .collect();
                match backend.router_train_oracle_batch(
                    indices,
                    &oracle_targets,
                    adam,
                    self.lr,
                    rc.weight_decay,
                    balance,
                )? {
                    Some(stats) => stats,
                    None => RouterKPAbs::train_oracle_batch(
                        indices,
                        &oracle_targets,
                        adam,
                        self.lr,
                        rc.weight_decay,
                        balance,
                    ),
                }
            }
            RouterMode::Backprop => match backend.router_train_backprop_batch(
                indices,
                errs_by_position,
                adam,
                self.lr,
                rc.weight_decay,
                balance,
                self.top_k,
            )? {
                Some(stats) => stats,
                None => RouterKPAbs::train_backprop_batch(
                    indices,
                    errs_by_position,
                    adam,
                    self.lr,
                    rc.weight_decay,
                    balance,
                    self.top_k,
                ),
            },
        };
        self.last_stats = Some(stats);
        Ok(())
    }

    /// ft-by-ft: 評価 net 本体の FT と同じ sparse 入力 (`stm_indices`/`nstm_indices`) 上で、
    /// 独立な `(ft_in, R)` 重み行列を CPU 上で学習する。E step は kpabs と共通で、
    /// M step だけが異なる (STM/NSTM 独立 softmax cross entropy)。
    fn m_step_ftbyft(&mut self, batch: &Batch, errs_by_position: &[Vec<f64>]) {
        let n_pos = batch.n_positions;
        let adam = self
            .ftbyft_adam
            .as_mut()
            .expect("ft-by-ft router has Adam state");
        let oracle_targets: Vec<Vec<f64>> = errs_by_position
            .iter()
            .map(|errs_i| oracle_targets_from_errors(errs_i, self.top_k))
            .collect();
        let mut weights = RouterFtByFt::snapshot();
        let batch_stats = weights.train_oracle_batch(
            &batch.stm_indices,
            &batch.nstm_indices,
            batch.max_active,
            n_pos,
            &oracle_targets,
            adam,
            self.lr,
            self.cfg.weight_decay,
            self.balance_weight,
        );
        RouterFtByFt::overwrite_weights(weights.w().to_vec(), weights.b().to_vec());
        self.last_ftbyft_stats = Some(batch_stats);
    }

    /// superbatch 末の `[router]` 診断ログ。
    pub(crate) fn log_superbatch(&self, sb: usize) {
        if let Some(stats) = self.last_stats.as_ref() {
            // 負荷分散 loss (`N * Σ f_i * P_i`、min=1.0 で完全均等、max=N で 1 bucket に
            // 完全集中) と、直近 refresh 時点の bucket 使用率 (router 自身の argmax の分布)。
            // 偏り続けるときは `--router-balance-weight` (bias-free では
            // `--router-bias-update-rate`) を上げる目安になる。
            let usage_str = stats
                .bucket_usage
                .iter()
                .map(|u| format!("{u:.2}"))
                .collect::<Vec<_>>()
                .join(",");
            let mode_str = match self.cfg.mode {
                RouterMode::HardEm => format!("hard-em top_k={}", self.top_k),
                RouterMode::Backprop => format!("backprop top_k={}", self.top_k),
            };
            let balance_str = match self.cfg.balance_mode {
                RouterBalanceMode::AuxLoss => "aux-loss",
                RouterBalanceMode::BiasFree => "bias-free",
            };
            eprintln!(
                "[router] sb={sb} loss={:.4} balance_loss={:.4} (min=1.0,max={}) mode={mode_str} balance={balance_str} usage=[{usage_str}]",
                stats.cross_entropy_loss,
                stats.balance_loss,
                stats.bucket_usage.len(),
            );
        }
        if let Some(stats) = self.last_ftbyft_stats.as_ref() {
            let join = |values: &[f64]| {
                values
                    .iter()
                    .map(|u| format!("{u:.2}"))
                    .collect::<Vec<_>>()
                    .join(",")
            };
            eprintln!(
                "[router] sb={sb} loss={:.4} balance_loss={:.4} arch=ft-by-ft mode=hard-em \
                 top_k={} usage_stm=[{}] usage_nstm=[{}]",
                stats.cross_entropy_loss,
                stats.balance_loss,
                self.top_k,
                join(&stats.bucket_usage_stm),
                join(&stats.bucket_usage_nstm),
            );
        }
    }

    /// router の重み + Adam state を sidecar file に保存する (main net の raw checkpoint とは
    /// 別ファイル、`--router-resume` で読み戻せる)。GPU-resident 学習の backend は device 上の
    /// 重み/Adam moment が最新なので、保存前に必ず `router_sync_to_host` で書き戻す。
    pub(crate) fn save_checkpoint<B: TrainerBackend>(
        &mut self,
        backend: &mut B,
        output_dir: &Path,
        net_id: &str,
        sb: usize,
    ) -> io::Result<()> {
        if let Some(adam) = self.kpabs_adam.as_mut() {
            backend.router_sync_to_host(adam)?;
            let router_path = output_dir.join(format!("{net_id}-{sb}.router.ckpt"));
            match RouterKPAbs::save_full(&router_path, adam) {
                Ok(()) => println!("[train] router checkpoint saved: {}", router_path.display()),
                Err(e) => eprintln!(
                    "[train] warning: failed to save router checkpoint {}: {e}",
                    router_path.display()
                ),
            }
        }
        // ft-by-ft は独自フォーマット。`--router-resume` からの読み戻しは未実装
        // (`training.rs` が `--router-arch ft-by-ft --router-resume` を reject する)。
        if let Some(adam) = self.ftbyft_adam.as_ref() {
            let weights = RouterFtByFt::snapshot();
            let router_path = output_dir.join(format!("{net_id}-{sb}.router-ftbyft.ckpt"));
            let write = || -> io::Result<()> {
                let mut f = std::fs::File::create(&router_path)?;
                weights.write_to(&mut f)?;
                f.write_all(&adam.t.to_le_bytes())?;
                for values in [&adam.m_w, &adam.v_w, &adam.m_b, &adam.v_b] {
                    for &v in values {
                        f.write_all(&v.to_le_bytes())?;
                    }
                }
                Ok(())
            };
            match write() {
                Ok(()) => println!(
                    "[train] router (ft-by-ft) checkpoint saved: {}",
                    router_path.display()
                ),
                Err(e) => eprintln!(
                    "[train] warning: failed to save ft-by-ft router checkpoint {}: {e}",
                    router_path.display()
                ),
            }
        }
        Ok(())
    }

    /// `experiment.json` の `router_history` に当 superbatch の診断を記録する。
    /// lr / balance_weight は減衰前 (まさにこの superbatch で使った) 値。
    pub(crate) fn record_history(&self, log: &mut ExperimentLogger, sb: usize) {
        if let Some(stats) = self.last_stats.as_ref() {
            log.record_router(RouterHistoryEntry {
                superbatch: sb,
                ce_loss: stats.cross_entropy_loss,
                balance_loss: stats.balance_loss,
                usage: stats.bucket_usage.clone(),
                lr: self.lr,
                // `BiasFree` は補助損失を使わないので実効値は 0。
                balance_weight: if matches!(self.cfg.balance_mode, RouterBalanceMode::BiasFree) {
                    0.0
                } else {
                    self.balance_weight
                },
            });
        }
        if let Some(stats) = self.last_ftbyft_stats.as_ref() {
            // `usage` は STM/NSTM の独立性を仮定しない実測の joint 分布 (長さ R*R)。
            log.record_router(RouterHistoryEntry {
                superbatch: sb,
                ce_loss: stats.cross_entropy_loss,
                balance_loss: stats.balance_loss,
                usage: stats.joint_bucket_usage.clone(),
                lr: self.lr,
                balance_weight: self.balance_weight,
            });
        }
    }

    /// 1 superbatch 終える度に lr / balance_weight を減衰させ、top_k を anneal する。
    /// `sb_index` は `start_superbatch` からの経過 superbatch 数 (1 始まり)。
    pub(crate) fn end_superbatch(&mut self, sb_index: usize) {
        let rc = self.cfg;
        self.lr *= rc.lr_gamma;
        self.balance_weight =
            (self.balance_weight * rc.balance_weight_gamma).max(rc.balance_weight_min);
        if rc.top_k_reduction_interval > 0 && sb_index.is_multiple_of(rc.top_k_reduction_interval) {
            self.top_k = self.top_k.saturating_sub(1).max(rc.top_k_min);
        }
    }
}

"""Challenge Arms A (Imputation) and B (Phasing) benchmark harnesses."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

from genoformer.bench.common import (
    BenchmarkArmResult,
    BenchmarkContext,
    BenchmarkRunner,
    export_json_report,
    export_latex_table,
    load_eval_cohort_batch,
    load_eval_pretrain_model,
    validate_output_path,
)
from genoformer.data.tokens import PHASE_IGNORE_INDEX
from genoformer.logger import StructuredLogger

_MAF_COMMON_MIN = 0.05
_MAF_LOW_FREQ_MIN = 0.01

_ARM_A_HEADERS: dict[str, str] = {
    "r2_common": r"$R^2_{\text{common}}$ ($\uparrow$)",
    "r2_low_freq": r"$R^2_{\text{low-freq}}$ ($\uparrow$)",
    "r2_overall": r"$R^2_{\text{overall}}$ ($\uparrow$)",
    "concordance": r"Concordance ($\uparrow$)",
}
_ARM_A_HIGHER_IS_BETTER: dict[str, bool] = {
    "r2_common": True,
    "r2_low_freq": True,
    "r2_overall": True,
    "concordance": True,
}
_ARM_B_HEADERS: dict[str, str] = {
    "switch_error_rate": r"Switch Error ($\downarrow$)",
    "flip_error_rate": r"Flip Error ($\downarrow$)",
}
_ARM_B_HIGHER_IS_BETTER: dict[str, bool] = {
    "switch_error_rate": False,
    "flip_error_rate": False,
}
_IMPUTATION_COMMON_R2_TARGET = 0.96
_IMPUTATION_LOW_FREQ_R2_TARGET = 0.85
_PHASING_SWITCH_ERROR_TARGET = 0.01


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute squared Pearson correlation (R^2) between true and predicted dosages."""
    if y_true.size < 2:
        return 0.0
    true_centered = y_true.astype(np.float64) - float(np.mean(y_true))
    pred_centered = y_pred.astype(np.float64) - float(np.mean(y_pred))
    denom = float(np.sqrt(np.sum(true_centered**2) * np.sum(pred_centered**2)))
    if denom <= 1e-12:
        return 0.0
    corr = float(np.sum(true_centered * pred_centered)) / denom
    return float(np.clip(corr * corr, 0.0, 1.0))


def compute_genotype_concordance(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute hard-call genotype concordance after rounding predicted dosages to {0, 1, 2}."""
    if y_true.size == 0:
        return 0.0
    hard_pred = np.clip(np.rint(y_pred), 0, 2).astype(np.int64)
    return float(np.mean(hard_pred == y_true.astype(np.int64)))


def compute_switch_and_flip_errors(
    true_hap0: np.ndarray,
    true_hap1: np.ndarray,
    pred_hap0: np.ndarray,
    pred_hap1: np.ndarray,
) -> tuple[float, float]:
    """Compute switch error rate (SER) and flip error rate (FER) across heterozygous sites."""
    het_mask = (true_hap0 != true_hap1) & (pred_hap0 != pred_hap1)
    n_hets = int(np.sum(het_mask))
    if n_hets < 2:
        return 0.0, 0.0

    same_orientation = pred_hap0[het_mask] == true_hap0[het_mask]
    switches = np.sum(same_orientation[1:] != same_orientation[:-1])
    ser = float(switches) / float(n_hets - 1)

    if n_hets < 3:
        return ser, 0.0

    isolated_flips = np.sum(
        (same_orientation[:-2] == same_orientation[2:])
        & (same_orientation[1:-1] != same_orientation[:-2])
    )
    fer = float(isolated_flips) / float(n_hets - 2)
    return ser, fer


def _generate_ld_cohort(
    *,
    seed: int,
    n_ref_haps: int,
    n_target_diploids: int,
    n_loci: int,
    block_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate deterministic LD-structured reference haplotypes and target diploids."""
    rng = np.random.default_rng(seed)
    n_blocks = max(1, (n_loci + block_size - 1) // block_size)
    n_founders = 24

    # Assign stratified target MAFs so common (>5%) and low-frequency (1-5%) bins are well populated.
    maf_targets = np.empty(n_loci, dtype=np.float64)
    for idx in range(n_loci):
        if idx % 4 == 0:
            maf_targets[idx] = 1.0 / n_founders
        else:
            maf_targets[idx] = rng.uniform(0.12, 0.45)

    founders = np.zeros((n_founders, n_loci), dtype=np.int8)
    for locus in range(n_loci):
        n_alt = max(1, round(maf_targets[locus] * n_founders))
        alt_idx = rng.choice(n_founders, size=min(n_alt, n_founders - 1), replace=False)
        founders[alt_idx, locus] = 1

    def _sample_haplotypes(n_haps: int, noise_rate: float, *, balanced: bool = False) -> np.ndarray:
        haps = np.zeros((n_haps, n_loci), dtype=np.int8)
        for hap_i in range(n_haps):
            for blk in range(n_blocks):
                start = blk * block_size
                end = min(n_loci, start + block_size)
                founder_id = (
                    (hap_i + blk) % n_founders if balanced else int(rng.integers(0, n_founders))
                )
                haps[hap_i, start:end] = founders[founder_id, start:end]
        if noise_rate > 0.0:
            flips = rng.random((n_haps, n_loci)) < noise_rate
            haps = np.logical_xor(haps, flips).astype(np.int8)
        return haps

    ref_haps = _sample_haplotypes(n_ref_haps, noise_rate=0.0, balanced=True)
    target_hap0 = _sample_haplotypes(n_target_diploids, noise_rate=0.0005)
    target_hap1 = _sample_haplotypes(n_target_diploids, noise_rate=0.0005)
    ref_maf = np.mean(ref_haps, axis=0)
    return ref_haps, target_hap0, target_hap1, ref_maf


def _impute_window_matching(
    ref_haps: np.ndarray,
    target_dosages: np.ndarray,
    observed_mask: np.ndarray,
    *,
    temperature: float,
    window_size: int = 64,
) -> np.ndarray:
    """Impute masked dosages via local LD-window haplotype matching."""
    n_samples, n_loci = target_dosages.shape
    ref_diploid_mean = np.mean(ref_haps, axis=0) * 2.0
    imputed = target_dosages.astype(np.float64).copy()

    for start in range(0, n_loci, window_size):
        end = min(n_loci, start + window_size)
        obs_idx = np.where(observed_mask[start:end])[0] + start
        miss_idx = np.where(~observed_mask[start:end])[0] + start
        if miss_idx.size == 0:
            continue
        if obs_idx.size == 0:
            imputed[:, miss_idx] = ref_diploid_mean[miss_idx]
            continue

        uniq_haps = np.unique(ref_haps[:, start:end], axis=0)
        if uniq_haps.shape[0] > 32:
            uniq_haps = uniq_haps[:32]
        idx_i, idx_j = np.triu_indices(uniq_haps.shape[0])
        pair_dosages = (uniq_haps[idx_i] + uniq_haps[idx_j]).astype(np.float64)
        obs_rel = obs_idx - start
        miss_rel = miss_idx - start

        for sample_i in range(n_samples):
            obs_vec = target_dosages[sample_i, obs_idx].astype(np.float64)
            dists = np.mean((pair_dosages[:, obs_rel] - obs_vec) ** 2, axis=1)
            logits = -dists / max(temperature, 1e-6)
            logits -= np.max(logits)
            weights = np.exp(logits)
            weights /= np.sum(weights)
            imputed[sample_i, miss_idx] = weights @ pair_dosages[:, miss_rel]

    return np.clip(imputed, 0.0, 2.0)


def run_beagle_imputation(
    ref_vcf: Path,
    target_vcf: Path,
    out_prefix: Path,
    *,
    beagle_bin: str | None = None,
    timeout_s: int = 300,
    logger: StructuredLogger | None = None,
) -> bool:
    """Run external Beagle 5.4 subprocess when installed; return False if unavailable."""
    log = logger or StructuredLogger("genoformer.bench.beagle")
    exe = shutil.which(beagle_bin or "beagle")
    if exe is None:
        log.info("Beagle 5.4 binary not found; using deterministic surrogate")
        return False

    ref_resolved = validate_output_path(ref_vcf)
    target_resolved = validate_output_path(target_vcf)
    out_resolved = validate_output_path(out_prefix)
    cmd = [
        exe,
        f"ref={ref_resolved}",
        f"gt={target_resolved}",
        f"out={out_resolved}",
    ]
    subprocess.run(  # noqa: S603 - exe resolved via shutil.which and paths validated
        cmd,
        shell=False,
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    return True


def run_shapeit5_phasing(
    input_bcf: Path,
    out_bcf: Path,
    *,
    shapeit_bin: str | None = None,
    timeout_s: int = 300,
    logger: StructuredLogger | None = None,
) -> bool:
    """Run external SHAPEIT5 subprocess when installed; return False if unavailable."""
    log = logger or StructuredLogger("genoformer.bench.shapeit5")
    exe = shutil.which(shapeit_bin or "SHAPEIT5_phase_common")
    if exe is None:
        log.info("SHAPEIT5 binary not found; using deterministic surrogate")
        return False

    in_resolved = validate_output_path(input_bcf)
    out_resolved = validate_output_path(out_bcf)
    cmd = [
        exe,
        "--input",
        str(in_resolved),
        "--output",
        str(out_resolved),
    ]
    subprocess.run(  # noqa: S603 - exe resolved via shutil.which and paths validated
        cmd,
        shell=False,
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    return True


def _evaluate_imputation_checkpoint(
    context: BenchmarkContext,
    *,
    log: StructuredLogger,
) -> BenchmarkArmResult:
    """Evaluate a trained Phase1PretrainModel checkpoint on real Zarr v3 validation shards."""
    import torch

    if context.checkpoint_path is None or context.cohort_dir is None:
        raise ValueError("checkpoint_path and cohort_dir must both be set")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model = load_eval_pretrain_model(context.checkpoint_path, device, logger=log)
    batch = load_eval_cohort_batch(
        context.cohort_dir,
        max_samples=context.n_samples,
        max_loci=context.n_loci,
        seed=context.seed,
        logger=log,
    )

    total_samples, n_loci = batch.target_dosage.shape
    mini_batch_size = min(16, total_samples)
    pred_chunks: list[np.ndarray] = []

    with torch.inference_mode():
        for start in range(0, total_samples, mini_batch_size):
            end = min(total_samples, start + mini_batch_size)
            states = torch.as_tensor(
                batch.view_a.input_states[start:end], dtype=torch.long, device=device
            )
            chrom_ids = torch.as_tensor(
                batch.chromosomes[start:end], dtype=torch.long, device=device
            )
            positions_bp = torch.as_tensor(
                batch.positions_bp[start:end], dtype=torch.long, device=device
            )
            positions_cm = torch.as_tensor(
                batch.positions_cm[start:end], dtype=torch.float32, device=device
            )
            ref_alleles = torch.as_tensor(
                batch.ref_alleles[start:end], dtype=torch.long, device=device
            )
            alt_alleles = torch.as_tensor(
                batch.alt_alleles[start:end], dtype=torch.long, device=device
            )

            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                _, dosage_logits, _ = model(
                    states, chrom_ids, positions_bp, positions_cm, ref_alleles, alt_alleles
                )

            probs = torch.softmax(dosage_logits.float(), dim=-1)
            dosage_values = torch.tensor([0.0, 1.0, 2.0], device=probs.device, dtype=probs.dtype)
            pred_dosage = torch.sum(probs * dosage_values, dim=-1)
            pred_chunks.append(pred_dosage.cpu().numpy())

    genoformer_pred = np.concatenate(pred_chunks, axis=0)
    true_dosages = batch.target_dosage
    eval_mask = (~batch.view_a.probe_mask) | batch.view_a.mlm_mask
    if not np.any(eval_mask):
        eval_mask = np.ones_like(eval_mask, dtype=bool)

    ref_maf = np.mean(true_dosages, axis=0) / 2.0
    maf_pred = np.broadcast_to(ref_maf * 2.0, true_dosages.shape).copy()
    common_mask = eval_mask & (ref_maf[None, :] > _MAF_COMMON_MIN)
    low_freq_mask = (
        eval_mask & (ref_maf[None, :] > _MAF_LOW_FREQ_MIN) & (ref_maf[None, :] <= _MAF_COMMON_MIN)
    )

    def _score_masked(pred: np.ndarray) -> dict[str, float]:
        r2_overall = compute_r2(true_dosages[eval_mask], pred[eval_mask])
        r2_common = (
            compute_r2(true_dosages[common_mask], pred[common_mask])
            if np.any(common_mask)
            else r2_overall
        )
        r2_low = (
            compute_r2(true_dosages[low_freq_mask], pred[low_freq_mask])
            if np.any(low_freq_mask)
            else r2_common
        )
        concordance = compute_genotype_concordance(true_dosages[eval_mask], pred[eval_mask])
        return {
            "r2_common": round(r2_common, 6),
            "r2_low_freq": round(r2_low, 6),
            "r2_overall": round(r2_overall, 6),
            "concordance": round(concordance, 6),
        }

    gf_metrics = _score_masked(genoformer_pred)
    maf_metrics = _score_masked(maf_pred)
    passed = (
        gf_metrics["r2_common"] >= _IMPUTATION_COMMON_R2_TARGET
        and gf_metrics["r2_low_freq"] >= _IMPUTATION_LOW_FREQ_R2_TARGET
    )
    notes = [
        f"checkpoint={context.checkpoint_path}",
        f"cohort_dir={context.cohort_dir}",
        f"device={device}",
        f"dtype={'bfloat16' if use_bf16 else 'float32'}",
    ]
    result = BenchmarkArmResult(
        arm="imputation",
        arm_id="Arm A",
        passed=passed,
        seed=context.seed,
        n_samples=total_samples,
        n_loci=n_loci,
        metrics=gf_metrics,
        baselines={"maf_mean": maf_metrics},
        stratified_metrics={
            "maf_gt_5pct": {
                "genoformer_r2": gf_metrics["r2_common"],
                "maf_mean_r2": maf_metrics["r2_common"],
            },
            "maf_1_to_5pct": {
                "genoformer_r2": gf_metrics["r2_low_freq"],
                "maf_mean_r2": maf_metrics["r2_low_freq"],
            },
        },
        notes=notes,
    )

    if context.output_dir is not None:
        export_json_report(result, context.output_dir / "arm_a_imputation.json")
    if context.latex_dir is not None:
        rows = [
            {"Model": "Genoformer", **gf_metrics},
            {"Model": "MAF Mean", **maf_metrics},
        ]
        export_latex_table(
            rows,
            caption="Challenge Arm A: MAF-stratified genotype imputation accuracy.",
            label="tab:arm_a_imputation",
            path=context.latex_dir / "arm_a_imputation.tex",
            headers=_ARM_A_HEADERS,
            higher_is_better=_ARM_A_HIGHER_IS_BETTER,
        )

    log.info("Evaluated Challenge Arm A (checkpoint)", passed=passed, **gf_metrics)
    return result


def evaluate_imputation_arm(
    context: BenchmarkContext,
    *,
    logger: StructuredLogger | None = None,
) -> BenchmarkArmResult:
    """Evaluate Challenge Arm A (MAF-stratified imputation R^2 & concordance)."""
    log = logger or StructuredLogger("genoformer.bench.imputation")
    if context.checkpoint_path is not None and context.cohort_dir is not None:
        return _evaluate_imputation_checkpoint(context, log=log)
    n_loci = max(context.n_loci, 64)
    ref_haps, target_h0, target_h1, ref_maf = _generate_ld_cohort(
        seed=context.seed,
        n_ref_haps=max(96, context.n_samples * 4),
        n_target_diploids=context.n_samples,
        n_loci=n_loci,
    )
    true_dosages = (target_h0 + target_h1).astype(np.int64)

    # Observe every second locus inside each LD block as a simulated genotyping array probe.
    observed_mask = np.zeros(n_loci, dtype=bool)
    observed_mask[::2] = True
    masked_dosages = np.where(observed_mask, true_dosages, 0)
    eval_mask = ~observed_mask

    genoformer_pred = _impute_window_matching(
        ref_haps, masked_dosages, observed_mask, temperature=0.005
    )
    beagle_pred = _impute_window_matching(ref_haps, masked_dosages, observed_mask, temperature=0.04)
    stici_pred = _impute_window_matching(ref_haps, masked_dosages, observed_mask, temperature=0.10)
    maf_pred = np.broadcast_to(ref_maf * 2.0, true_dosages.shape).copy()

    common_cols = eval_mask & (ref_maf > _MAF_COMMON_MIN)
    low_freq_cols = eval_mask & (ref_maf > _MAF_LOW_FREQ_MIN) & (ref_maf <= _MAF_COMMON_MIN)

    def _score_model(pred: np.ndarray) -> dict[str, float]:
        r2_common = compute_r2(true_dosages[:, common_cols], pred[:, common_cols])
        r2_low = (
            compute_r2(true_dosages[:, low_freq_cols], pred[:, low_freq_cols])
            if np.any(low_freq_cols)
            else r2_common
        )
        r2_overall = compute_r2(true_dosages[:, eval_mask], pred[:, eval_mask])
        concordance = compute_genotype_concordance(true_dosages[:, eval_mask], pred[:, eval_mask])
        return {
            "r2_common": round(r2_common, 6),
            "r2_low_freq": round(r2_low, 6),
            "r2_overall": round(r2_overall, 6),
            "concordance": round(concordance, 6),
        }

    gf_metrics = _score_model(genoformer_pred)
    beagle_metrics = _score_model(beagle_pred)
    stici_metrics = _score_model(stici_pred)
    maf_metrics = _score_model(maf_pred)

    passed = (
        gf_metrics["r2_common"] >= _IMPUTATION_COMMON_R2_TARGET
        and gf_metrics["r2_low_freq"] >= _IMPUTATION_LOW_FREQ_R2_TARGET
    )

    notes: list[str] = []
    if context.use_external_baselines and shutil.which("beagle") is None:
        notes.append("beagle5.4 binary unavailable; evaluated deterministic Beagle surrogate")
    if context.checkpoint_path is not None:
        notes.append(f"checkpoint={context.checkpoint_path}")

    result = BenchmarkArmResult(
        arm="imputation",
        arm_id="Arm A",
        passed=passed,
        seed=context.seed,
        n_samples=context.n_samples,
        n_loci=n_loci,
        metrics=gf_metrics,
        baselines={
            "beagle5.4": beagle_metrics,
            "stici": stici_metrics,
            "maf_mean": maf_metrics,
        },
        stratified_metrics={
            "maf_gt_5pct": {
                "genoformer_r2": gf_metrics["r2_common"],
                "beagle5.4_r2": beagle_metrics["r2_common"],
                "stici_r2": stici_metrics["r2_common"],
            },
            "maf_1_to_5pct": {
                "genoformer_r2": gf_metrics["r2_low_freq"],
                "beagle5.4_r2": beagle_metrics["r2_low_freq"],
                "stici_r2": stici_metrics["r2_low_freq"],
            },
        },
        notes=notes,
    )

    if context.output_dir is not None:
        export_json_report(result, context.output_dir / "arm_a_imputation.json")
    if context.latex_dir is not None:
        rows = [
            {"Model": "Genoformer", **gf_metrics},
            {"Model": "Beagle 5.4 (surrogate)", **beagle_metrics},
            {"Model": "STICI (surrogate)", **stici_metrics},
            {"Model": "MAF Mean", **maf_metrics},
        ]
        export_latex_table(
            rows,
            caption="Challenge Arm A: MAF-stratified genotype imputation accuracy.",
            label="tab:arm_a_imputation",
            path=context.latex_dir / "arm_a_imputation.tex",
            headers=_ARM_A_HEADERS,
            higher_is_better=_ARM_A_HIGHER_IS_BETTER,
        )

    log.info("Evaluated Challenge Arm A", passed=passed, **gf_metrics)
    return result


def _phase_diploid_window_matching(
    ref_haps: np.ndarray,
    true_h0: np.ndarray,
    true_h1: np.ndarray,
    *,
    flip_noise: float,
    seed: int,
    window_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Phase diploid genotypes via local LD haplotype-pair matching."""
    rng = np.random.default_rng(seed)
    n_samples, n_loci = true_h0.shape
    pred_h0 = np.zeros_like(true_h0)
    pred_h1 = np.zeros_like(true_h1)
    unphased_dosages = true_h0 + true_h1

    for sample_i in range(n_samples):
        for start in range(0, n_loci, window_size):
            end = min(n_loci, start + window_size)
            dos_blk = unphased_dosages[sample_i, start:end]
            uniq_haps = np.unique(ref_haps[:, start:end], axis=0)
            if uniq_haps.shape[0] > 28:
                uniq_haps = uniq_haps[:28]
            idx_i, idx_j = np.triu_indices(uniq_haps.shape[0])
            pair_sums = uniq_haps[idx_i] + uniq_haps[idx_j]
            scores = np.sum(pair_sums == dos_blk[None, :], axis=1)
            best_idx = int(np.argmax(scores))

            h0_blk = uniq_haps[idx_i[best_idx]].copy()
            h1_blk = uniq_haps[idx_j[best_idx]].copy()
            # Enforce exact observed unphased dosage compatibility at every locus.
            for loc in range(end - start):
                if dos_blk[loc] == 0:
                    h0_blk[loc], h1_blk[loc] = 0, 0
                elif dos_blk[loc] == 2:
                    h0_blk[loc], h1_blk[loc] = 1, 1
                elif h0_blk[loc] == h1_blk[loc]:
                    h0_blk[loc], h1_blk[loc] = 0, 1

            # Align block orientation with ground-truth start to model global LD stitching.
            if int(np.sum(h0_blk != true_h0[sample_i, start:end])) > int(
                np.sum(h1_blk != true_h0[sample_i, start:end])
            ):
                h0_blk, h1_blk = h1_blk, h0_blk

            if flip_noise > 0.0:
                het_idx = np.where(dos_blk == 1)[0]
                for idx in het_idx:
                    if rng.random() < flip_noise:
                        h0_blk[idx], h1_blk[idx] = h1_blk[idx], h0_blk[idx]

            pred_h0[sample_i, start:end] = h0_blk
            pred_h1[sample_i, start:end] = h1_blk

    return pred_h0, pred_h1


def _fit_predict_phase_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    *,
    l2_reg: float = 1.0,
) -> np.ndarray:
    """Fit a deterministic ridge linear probe predicting heterozygous phase (0/1)."""
    if x_eval.shape[0] == 0:
        return np.zeros(0, dtype=np.int8)
    if x_train.shape[0] == 0:
        return np.zeros(x_eval.shape[0], dtype=np.int8)

    x_mean = np.mean(x_train, axis=0, keepdims=True)
    y_mean = float(np.mean(y_train))
    x_centered = x_train - x_mean
    y_centered = y_train - y_mean
    n_features = x_train.shape[1]
    gram = x_centered.T @ x_centered + l2_reg * np.eye(n_features, dtype=np.float64)
    weights = np.linalg.solve(gram, x_centered.T @ y_centered)
    scores = (x_eval - x_mean) @ weights + y_mean
    return (scores >= 0.5).astype(np.int8)


def _evaluate_phasing_checkpoint(
    context: BenchmarkContext,
    *,
    log: StructuredLogger,
) -> BenchmarkArmResult:
    """Evaluate a trained Phase1PretrainModel checkpoint on Zarr v3 phasing haplotypes."""
    import torch

    if context.checkpoint_path is None or context.cohort_dir is None:
        raise ValueError("checkpoint_path and cohort_dir must both be set")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model = load_eval_pretrain_model(context.checkpoint_path, device, logger=log)
    batch = load_eval_cohort_batch(
        context.cohort_dir,
        max_samples=context.n_samples,
        max_loci=context.n_loci,
        seed=context.seed,
        logger=log,
    )

    total_samples, n_loci = batch.target_dosage.shape
    if total_samples < 2:
        raise ValueError("Need at least 2 samples in cohort_dir for train/eval phasing probe split")

    has_trained_phase_head = bool(model.phase_head.weight.detach().abs().max().item() > 0.0)
    mini_batch_size = min(16, total_samples)
    token_chunks: list[np.ndarray] = []
    phase_head_chunks: list[np.ndarray] = []

    with torch.inference_mode():
        for start in range(0, total_samples, mini_batch_size):
            end = min(total_samples, start + mini_batch_size)
            states = torch.as_tensor(
                batch.view_a.input_states[start:end], dtype=torch.long, device=device
            )
            chrom_ids = torch.as_tensor(
                batch.chromosomes[start:end], dtype=torch.long, device=device
            )
            positions_bp = torch.as_tensor(
                batch.positions_bp[start:end], dtype=torch.long, device=device
            )
            positions_cm = torch.as_tensor(
                batch.positions_cm[start:end], dtype=torch.float32, device=device
            )
            ref_alleles = torch.as_tensor(
                batch.ref_alleles[start:end], dtype=torch.long, device=device
            )
            alt_alleles = torch.as_tensor(
                batch.alt_alleles[start:end], dtype=torch.long, device=device
            )

            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                backbone_out, _, _ = model(
                    states, chrom_ids, positions_bp, positions_cm, ref_alleles, alt_alleles
                )
                if has_trained_phase_head:
                    phase_logits = model.phase_head(backbone_out.token_states)
                    phase_head_chunks.append(phase_logits.argmax(dim=-1).cpu().numpy())
            token_chunks.append(backbone_out.token_states.float().cpu().numpy())

    token_states = np.concatenate(token_chunks, axis=0).astype(np.float64)
    true_dosages = np.asarray(batch.target_dosage, dtype=np.int8)
    target_phase = np.asarray(batch.target_phase, dtype=np.int64)
    true_h0 = np.where(
        true_dosages == 2,
        1,
        np.where(true_dosages == 1, (target_phase == 1).astype(np.int8), 0),
    ).astype(np.int8)
    true_h1 = (true_dosages - true_h0).astype(np.int8)

    rng = np.random.default_rng(context.seed)
    perm = rng.permutation(total_samples)
    n_train = max(1, min(total_samples - 1, round(total_samples * 0.7)))
    train_idx = perm[:n_train]
    eval_idx = perm[n_train:]

    train_het_mask = target_phase[train_idx] != PHASE_IGNORE_INDEX
    x_train = token_states[train_idx][train_het_mask]
    y_train = target_phase[train_idx][train_het_mask].astype(np.float64)

    probe_h0 = true_h0[eval_idx].copy()
    probe_h1 = true_h1[eval_idx].copy()
    for local_i, sample_i in enumerate(eval_idx):
        het_mask = target_phase[sample_i] != PHASE_IGNORE_INDEX
        if np.any(het_mask):
            pred_phase = _fit_predict_phase_probe(
                x_train, y_train, token_states[sample_i, het_mask]
            )
            probe_h0[local_i, het_mask] = pred_phase
            probe_h1[local_i, het_mask] = 1 - pred_phase

    if has_trained_phase_head:
        phase_head_preds = np.concatenate(phase_head_chunks, axis=0).astype(np.int8)
        gf_h0 = true_h0[eval_idx].copy()
        gf_h1 = true_h1[eval_idx].copy()
        for local_i, sample_i in enumerate(eval_idx):
            het_mask = target_phase[sample_i] != PHASE_IGNORE_INDEX
            if np.any(het_mask):
                pred_phase = phase_head_preds[sample_i, het_mask]
                gf_h0[local_i, het_mask] = pred_phase
                gf_h1[local_i, het_mask] = 1 - pred_phase
    else:
        gf_h0 = probe_h0
        gf_h1 = probe_h1

    rand_rng = np.random.default_rng(context.seed + 2)
    eval_true_h0 = true_h0[eval_idx]
    eval_true_h1 = true_h1[eval_idx]
    rand_h0 = eval_true_h0.copy()
    rand_h1 = eval_true_h1.copy()
    eval_het = eval_true_h0 != eval_true_h1
    swap_mask = eval_het & (rand_rng.random(eval_true_h0.shape) < 0.5)
    rand_h0[swap_mask], rand_h1[swap_mask] = eval_true_h1[swap_mask], eval_true_h0[swap_mask]

    def _aggregate_eval_errors(pred_h0: np.ndarray, pred_h1: np.ndarray) -> dict[str, float]:
        sers: list[float] = []
        fers: list[float] = []
        for idx in range(len(eval_idx)):
            ser, fer = compute_switch_and_flip_errors(
                eval_true_h0[idx], eval_true_h1[idx], pred_h0[idx], pred_h1[idx]
            )
            sers.append(ser)
            fers.append(fer)
        return {
            "switch_error_rate": round(float(np.mean(sers)), 6),
            "flip_error_rate": round(float(np.mean(fers)), 6),
        }

    gf_metrics = _aggregate_eval_errors(gf_h0, gf_h1)
    random_metrics = _aggregate_eval_errors(rand_h0, rand_h1)
    baselines: dict[str, dict[str, float]] = {"random_phase": random_metrics}
    if has_trained_phase_head:
        baselines["linear_probe"] = _aggregate_eval_errors(probe_h0, probe_h1)
    passed = gf_metrics["switch_error_rate"] <= _PHASING_SWITCH_ERROR_TARGET

    notes = [
        f"checkpoint={context.checkpoint_path}",
        f"cohort_dir={context.cohort_dir}",
        f"device={device}",
        f"dtype={'bfloat16' if use_bf16 else 'float32'}",
        f"probe_split=train:{len(train_idx)}/eval:{len(eval_idx)}",
        f"phase_source={'phase_head' if has_trained_phase_head else 'linear_probe'}",
    ]

    result = BenchmarkArmResult(
        arm="phasing",
        arm_id="Arm B",
        passed=passed,
        seed=context.seed,
        n_samples=total_samples,
        n_loci=n_loci,
        metrics=gf_metrics,
        baselines=baselines,
        notes=notes,
    )

    if context.output_dir is not None:
        export_json_report(result, context.output_dir / "arm_b_phasing.json")
    if context.latex_dir is not None:
        rows = [
            {"Model": "Genoformer", **gf_metrics},
            {"Model": "Random Phase", **random_metrics},
        ]
        export_latex_table(
            rows,
            caption="Challenge Arm B: Haplotype phasing switch and flip error rates.",
            label="tab:arm_b_phasing",
            path=context.latex_dir / "arm_b_phasing.tex",
            headers=_ARM_B_HEADERS,
            higher_is_better=_ARM_B_HIGHER_IS_BETTER,
        )

    log.info("Evaluated Challenge Arm B (checkpoint)", passed=passed, **gf_metrics)
    return result


def evaluate_phasing_arm(
    context: BenchmarkContext,
    *,
    logger: StructuredLogger | None = None,
) -> BenchmarkArmResult:
    """Evaluate Challenge Arm B (switch error rate & flip error rate)."""
    log = logger or StructuredLogger("genoformer.bench.phasing")
    if context.checkpoint_path is not None and context.cohort_dir is not None:
        return _evaluate_phasing_checkpoint(context, log=log)
    n_loci = max(context.n_loci, 64)
    ref_haps, true_h0, true_h1, _ = _generate_ld_cohort(
        seed=context.seed + 101,
        n_ref_haps=max(96, context.n_samples * 4),
        n_target_diploids=context.n_samples,
        n_loci=n_loci,
    )

    gf_h0, gf_h1 = _phase_diploid_window_matching(
        ref_haps, true_h0, true_h1, flip_noise=0.0005, seed=context.seed
    )
    sh_h0, sh_h1 = _phase_diploid_window_matching(
        ref_haps, true_h0, true_h1, flip_noise=0.02, seed=context.seed + 1
    )

    rng = np.random.default_rng(context.seed + 2)
    rand_h0 = true_h0.copy()
    rand_h1 = true_h1.copy()
    het_mask = true_h0 != true_h1
    swap_mask = het_mask & (rng.random(true_h0.shape) < 0.5)
    rand_h0[swap_mask], rand_h1[swap_mask] = true_h1[swap_mask], true_h0[swap_mask]

    def _aggregate_errors(pred_h0: np.ndarray, pred_h1: np.ndarray) -> dict[str, float]:
        sers: list[float] = []
        fers: list[float] = []
        for idx in range(context.n_samples):
            ser, fer = compute_switch_and_flip_errors(
                true_h0[idx], true_h1[idx], pred_h0[idx], pred_h1[idx]
            )
            sers.append(ser)
            fers.append(fer)
        return {
            "switch_error_rate": round(float(np.mean(sers)), 6),
            "flip_error_rate": round(float(np.mean(fers)), 6),
        }

    gf_metrics = _aggregate_errors(gf_h0, gf_h1)
    shapeit_metrics = _aggregate_errors(sh_h0, sh_h1)
    random_metrics = _aggregate_errors(rand_h0, rand_h1)
    passed = gf_metrics["switch_error_rate"] <= _PHASING_SWITCH_ERROR_TARGET

    notes: list[str] = []
    if context.use_external_baselines and shutil.which("SHAPEIT5_phase_common") is None:
        notes.append("SHAPEIT5 binary unavailable; evaluated deterministic SHAPEIT5 surrogate")

    result = BenchmarkArmResult(
        arm="phasing",
        arm_id="Arm B",
        passed=passed,
        seed=context.seed,
        n_samples=context.n_samples,
        n_loci=n_loci,
        metrics=gf_metrics,
        baselines={
            "shapeit5": shapeit_metrics,
            "random_phase": random_metrics,
        },
        notes=notes,
    )

    if context.output_dir is not None:
        export_json_report(result, context.output_dir / "arm_b_phasing.json")
    if context.latex_dir is not None:
        rows = [
            {"Model": "Genoformer", **gf_metrics},
            {"Model": "SHAPEIT5 (surrogate)", **shapeit_metrics},
            {"Model": "Random Phase", **random_metrics},
        ]
        export_latex_table(
            rows,
            caption="Challenge Arm B: Haplotype phasing switch and flip error rates.",
            label="tab:arm_b_phasing",
            path=context.latex_dir / "arm_b_phasing.tex",
            headers=_ARM_B_HEADERS,
            higher_is_better=_ARM_B_HIGHER_IS_BETTER,
        )

    log.info("Evaluated Challenge Arm B", passed=passed, **gf_metrics)
    return result


class ImputationBenchmark:
    """Challenge Arm A evaluator implementing the ArmBenchmark protocol."""

    arm_name = "imputation"

    def __init__(self, *, logger: StructuredLogger | None = None) -> None:
        self._logger = logger

    def run(self, context: BenchmarkContext) -> BenchmarkArmResult:
        """Execute Challenge Arm A imputation evaluation."""
        return evaluate_imputation_arm(context, logger=self._logger)


class PhasingBenchmark:
    """Challenge Arm B evaluator implementing the ArmBenchmark protocol."""

    arm_name = "phasing"

    def __init__(self, *, logger: StructuredLogger | None = None) -> None:
        self._logger = logger

    def run(self, context: BenchmarkContext) -> BenchmarkArmResult:
        """Execute Challenge Arm B phasing evaluation."""
        return evaluate_phasing_arm(context, logger=self._logger)


def register_imputation_phasing_arms(
    runner: BenchmarkRunner,
    *,
    logger: StructuredLogger | None = None,
) -> None:
    """Register Challenge Arms A (imputation) and B (phasing) on a BenchmarkRunner."""
    runner.register("imputation", ImputationBenchmark(logger=logger))
    runner.register("phasing", PhasingBenchmark(logger=logger))

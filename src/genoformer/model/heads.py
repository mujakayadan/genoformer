"""Multi-task prediction heads and uncertainty-weighted loss for Genoformer."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor, nn
from torch.nn import functional as nnf

from genoformer.data.tokens import PHASE_IGNORE_INDEX
from genoformer.logger import StructuredLogger
from genoformer.model.config import GenoformerModelConfig

DEFAULT_ANCESTRY_LABELS: tuple[str, ...] = ("AFR", "EUR", "EAS", "SAS", "AMR")
TASK_NAMES: tuple[str, ...] = (
    "imputation",
    "phasing",
    "global_ancestry",
    "local_ancestry",
    "prs",
)
_IGNORE_INDEX = -100


class BackboneOutputLike(Protocol):
    """Structural interface satisfied by GenoformerBackbone outputs."""

    @property
    def token_states(self) -> Tensor: ...

    @property
    def block_states(self) -> Tensor: ...

    @property
    def genome_embedding(self) -> Tensor: ...


@dataclass(frozen=True, slots=True)
class GlobalAncestryOutput:
    """Dirichlet concentration parameters and normalized simplex proportions."""

    logits: Tensor
    concentrations: Tensor
    proportions: Tensor


@dataclass(frozen=True, slots=True)
class LocalAncestryOutput:
    """Per-locus and per-window local ancestry logits and posteriors."""

    emission_logits: Tensor
    smoothed_logits: Tensor
    posteriors: Tensor
    window_posteriors: Tensor


@dataclass(frozen=True, slots=True)
class PRSOutput:
    """Non-linear polygenic risk prediction with genotype-only fallback."""

    prediction: Tensor
    genotype_only_prediction: Tensor
    used_covariates: bool


@dataclass(frozen=True, slots=True)
class MultiTaskOutputs:
    """Bundled outputs from all five single-genome prediction heads."""

    imputation_logits: Tensor
    phasing_logits: Tensor
    global_ancestry: GlobalAncestryOutput
    local_ancestry: LocalAncestryOutput
    prs: PRSOutput


@dataclass(frozen=True, slots=True)
class MultiTaskTargets:
    """Optional ground-truth targets for computing active multi-task losses."""

    imputation_dosage: Tensor | None = None
    imputation_mask: Tensor | None = None
    phasing_orientation: Tensor | None = None
    global_ancestry: Tensor | None = None
    local_ancestry: Tensor | None = None
    phenotype: Tensor | None = None


@dataclass(frozen=True, slots=True)
class MultiTaskLossOutput:
    """Total and per-task uncertainty-weighted loss breakdown."""

    total_loss: Tensor
    task_losses: dict[str, Tensor]
    weighted_losses: dict[str, Tensor]
    task_weights: dict[str, Tensor]


def ancestry_labels_for_count(n_pops: int) -> tuple[str, ...]:
    """Return canonical population labels for a given ancestry count."""
    if n_pops <= 0:
        raise ValueError(f"n_pops must be >= 1, got {n_pops}")
    if n_pops == 3:
        return ("AFR", "EUR", "EAS")
    if n_pops <= len(DEFAULT_ANCESTRY_LABELS):
        return DEFAULT_ANCESTRY_LABELS[:n_pops]
    extra = tuple(f"POP_{idx}" for idx in range(len(DEFAULT_ANCESTRY_LABELS), n_pops))
    return DEFAULT_ANCESTRY_LABELS + extra


def _validate_token_states(token_states: Tensor, expected_dim: int) -> tuple[int, int]:
    """Validate 3D (B, L, d_model) token representation tensor."""
    if token_states.ndim != 3:
        raise ValueError(
            f"token_states must be 3D (B, L, d_model), got shape {tuple(token_states.shape)}"
        )
    batch_size, seq_len, dim = token_states.shape
    if batch_size < 1 or seq_len < 1:
        raise ValueError(f"token_states must be non-empty, got shape {tuple(token_states.shape)}")
    if dim != expected_dim:
        raise ValueError(f"token_states feature dim {dim} != expected d_model {expected_dim}")
    return int(batch_size), int(seq_len)


def _validate_genome_embedding(genome_embedding: Tensor, expected_dim: int) -> int:
    """Validate 2D (B, d_model) genome summary embedding tensor."""
    if genome_embedding.ndim != 2:
        raise ValueError(
            f"genome_embedding must be 2D (B, d_model), got shape {tuple(genome_embedding.shape)}"
        )
    batch_size, dim = genome_embedding.shape
    if batch_size < 1:
        raise ValueError(
            f"genome_embedding batch size must be >= 1, got shape {tuple(genome_embedding.shape)}"
        )
    if dim != expected_dim:
        raise ValueError(f"genome_embedding feature dim {dim} != expected d_model {expected_dim}")
    return int(batch_size)


def _log_semiring_matmul(left: Tensor, right: Tensor) -> Tensor:
    """Multiply two log-space transition matrices (..., K, K) in the (logsumexp, +) semiring."""
    # left: (..., K, K) -> (..., K, K, 1), right: (..., K, K) -> (..., 1, K, K)
    return torch.logsumexp(left.unsqueeze(-1) + right.unsqueeze(-3), dim=-2)


def _hillis_steele_log_scan(matrices: Tensor) -> Tensor:
    """Compute inclusive prefix products of (B, T, K, K) matrices in O(log T) parallel steps."""
    n_steps = matrices.shape[1]
    if n_steps == 0:
        return matrices
    current = matrices - matrices.amax(dim=(-2, -1), keepdim=True)
    offset = 1
    while offset < n_steps:
        shifted_left = current[:, :-offset]
        shifted_right = current[:, offset:]
        combined = _log_semiring_matmul(shifted_left, shifted_right)
        combined = combined - combined.amax(dim=(-2, -1), keepdim=True)
        current = torch.cat((current[:, :offset], combined), dim=1)
        offset *= 2
    return current


def _build_mlp(
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    *,
    dropout: float,
    layer_norm_eps: float,
) -> nn.Sequential:
    """Construct a LayerNorm + Linear + GELU + Dropout + Linear head projection."""
    return nn.Sequential(
        nn.LayerNorm(in_dim, eps=layer_norm_eps),
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, out_dim),
    )


class ImputationHead(nn.Module):
    """Predict masked biallelic allele dosage logits {0, 1, 2} from token states."""

    def __init__(
        self,
        config: GenoformerModelConfig,
        *,
        hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.d_model = config.d_model
        resolved_hidden = config.d_model if hidden_dim is None else hidden_dim
        if resolved_hidden < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {resolved_hidden}")
        self.net = _build_mlp(
            config.d_model,
            resolved_hidden,
            3,
            dropout=config.dropout,
            layer_norm_eps=config.layer_norm_eps,
        )

    def forward(self, token_states: Tensor) -> Tensor:
        """Project (B, L, d_model) token states to (B, L, 3) dosage logits."""
        _validate_token_states(token_states, self.d_model)
        return self.net(token_states)

    def compute_loss(
        self,
        logits: Tensor,
        targets: Tensor,
        *,
        mask: Tensor | None = None,
    ) -> Tensor:
        """Compute cross-entropy loss over valid/masked dosage targets in {0, 1, 2}."""
        if logits.ndim != 3 or logits.shape[2] != 3:
            raise ValueError(f"logits must have shape (B, L, 3), got {tuple(logits.shape)}")
        expected = logits.shape[:2]
        if targets.shape != expected:
            raise ValueError(f"targets shape {tuple(targets.shape)} != {tuple(expected)}")
        if targets.is_floating_point() or targets.dtype == torch.bool:
            raise ValueError(f"targets must have integer dtype, got {targets.dtype}")

        clean_targets = targets.to(dtype=torch.long)
        if mask is not None:
            if mask.shape != expected:
                raise ValueError(f"mask shape {tuple(mask.shape)} != {tuple(expected)}")
            clean_targets = torch.where(mask.bool(), clean_targets, _IGNORE_INDEX)

        valid = clean_targets != _IGNORE_INDEX
        if not bool(valid.any()):
            return logits.sum() * 0.0
        invalid_range = valid & ((clean_targets < 0) | (clean_targets > 2))
        if bool(invalid_range.any()):
            raise ValueError("Imputation dosage targets must be in {0, 1, 2} or -100")

        return nnf.cross_entropy(
            logits.float().reshape(-1, 3),
            clean_targets.reshape(-1),
            ignore_index=_IGNORE_INDEX,
        )


class PhasingHead(nn.Module):
    """Predict heterozygous haplotype phase orientation logits {0|1, 1|0} from token states."""

    def __init__(
        self,
        config: GenoformerModelConfig,
        *,
        hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.d_model = config.d_model
        resolved_hidden = config.d_model if hidden_dim is None else hidden_dim
        if resolved_hidden < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {resolved_hidden}")
        self.net = _build_mlp(
            config.d_model,
            resolved_hidden,
            2,
            dropout=config.dropout,
            layer_norm_eps=config.layer_norm_eps,
        )

    def forward(self, token_states: Tensor) -> Tensor:
        """Project (B, L, d_model) token states to (B, L, 2) phase orientation logits."""
        _validate_token_states(token_states, self.d_model)
        return self.net(token_states)

    def compute_loss(
        self,
        logits: Tensor,
        targets: Tensor,
        *,
        mask: Tensor | None = None,
    ) -> Tensor:
        """Compute cross-entropy over heterozygous phase targets {0, 1}, ignoring homozygous sites."""
        if logits.ndim != 3 or logits.shape[2] != 2:
            raise ValueError(f"logits must have shape (B, L, 2), got {tuple(logits.shape)}")
        expected = logits.shape[:2]
        if targets.shape != expected:
            raise ValueError(f"targets shape {tuple(targets.shape)} != {tuple(expected)}")
        if targets.is_floating_point() or targets.dtype == torch.bool:
            raise ValueError(f"targets must have integer dtype, got {targets.dtype}")

        clean_targets = targets.to(dtype=torch.long)
        clean_targets = torch.where(
            clean_targets == PHASE_IGNORE_INDEX, _IGNORE_INDEX, clean_targets
        )
        if mask is not None:
            if mask.shape != expected:
                raise ValueError(f"mask shape {tuple(mask.shape)} != {tuple(expected)}")
            clean_targets = torch.where(mask.bool(), clean_targets, _IGNORE_INDEX)

        valid = clean_targets != _IGNORE_INDEX
        if not bool(valid.any()):
            return logits.sum() * 0.0
        invalid_range = valid & ((clean_targets < 0) | (clean_targets > 1))
        if bool(invalid_range.any()):
            raise ValueError(f"Phasing targets must be in {{0, 1, {PHASE_IGNORE_INDEX}, -100}}")

        return nnf.cross_entropy(
            logits.float().reshape(-1, 2),
            clean_targets.reshape(-1),
            ignore_index=_IGNORE_INDEX,
        )


class GlobalAncestryHead(nn.Module):
    """Dirichlet / simplex global ancestry proportion predictor over genome embeddings."""

    def __init__(
        self,
        config: GenoformerModelConfig,
        *,
        hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.n_pops = config.n_ancestry_pops
        resolved_hidden = config.d_model if hidden_dim is None else hidden_dim
        if resolved_hidden < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {resolved_hidden}")
        self.net = _build_mlp(
            config.d_model,
            resolved_hidden,
            self.n_pops,
            dropout=config.dropout,
            layer_norm_eps=config.layer_norm_eps,
        )

    def forward(self, genome_embedding: Tensor) -> GlobalAncestryOutput:
        """Predict Dirichlet concentrations (>= 1.0) and normalized simplex proportions."""
        _validate_genome_embedding(genome_embedding, self.d_model)
        logits = self.net(genome_embedding)
        concentrations = nnf.softplus(logits.float()) + 1.0
        proportions = concentrations / concentrations.sum(dim=-1, keepdim=True)
        return GlobalAncestryOutput(
            logits=logits,
            concentrations=concentrations,
            proportions=proportions,
        )

    def compute_loss(self, output: GlobalAncestryOutput, targets: Tensor) -> Tensor:
        """Compute cross-entropy / L1 simplex loss for soft proportions or class indices."""
        batch_size, n_pops = output.proportions.shape
        if targets.ndim == 1:
            if targets.shape != (batch_size,):
                raise ValueError(
                    f"1D global ancestry targets must have shape ({batch_size},), got {tuple(targets.shape)}"
                )
            if targets.is_floating_point() or targets.dtype == torch.bool:
                raise ValueError(
                    f"1D global ancestry targets must have integer dtype, got {targets.dtype}"
                )
            target_probs = nnf.one_hot(targets.to(dtype=torch.long), num_classes=n_pops).to(
                dtype=torch.float32
            )
        elif targets.ndim == 2:
            if targets.shape != (batch_size, n_pops):
                raise ValueError(
                    f"global ancestry target shape {tuple(targets.shape)} != ({batch_size}, {n_pops})"
                )
            target_probs = targets.to(dtype=torch.float32)
            if not bool(torch.isfinite(target_probs).all()) or bool((target_probs < 0.0).any()):
                raise ValueError("global ancestry target proportions must be finite and >= 0")
            row_sums = target_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            target_probs = target_probs / row_sums
        else:
            raise ValueError(
                f"global ancestry targets must be 1D or 2D, got shape {tuple(targets.shape)}"
            )

        log_probs = torch.log(output.proportions.clamp_min(1e-7))
        soft_ce = -(target_probs * log_probs).sum(dim=-1).mean()
        l1_term = nnf.l1_loss(output.proportions, target_probs)
        return soft_ce + 0.05 * l1_term


class LocalAncestryHead(nn.Module):
    """Per-locus/window local ancestry logits with differentiable log-space HMM smoother."""

    def __init__(
        self,
        config: GenoformerModelConfig,
        *,
        lai_window_size: int = 64,
        hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        if lai_window_size < 1:
            raise ValueError(f"lai_window_size must be >= 1, got {lai_window_size}")
        self.d_model = config.d_model
        self.n_pops = config.n_ancestry_pops
        self.block_window_size = config.window_size
        self.lai_window_size = lai_window_size

        resolved_hidden = config.d_model if hidden_dim is None else hidden_dim
        if resolved_hidden < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {resolved_hidden}")

        self.token_norm = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.block_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.emission_net = _build_mlp(
            config.d_model,
            resolved_hidden,
            self.n_pops,
            dropout=config.dropout,
            layer_norm_eps=config.layer_norm_eps,
        )

        # Initialize log-potentials with a strong diagonal self-transition prior.
        init_trans = torch.full((self.n_pops, self.n_pops), -2.0, dtype=torch.float32)
        init_trans.fill_diagonal_(2.0)
        self.transition_logits = nn.Parameter(init_trans)
        self.raw_recomb_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def _expand_block_states(
        self,
        block_states: Tensor,
        batch_size: int,
        seq_len: int,
    ) -> Tensor:
        """Align (B, N_blocks, d_model) block summaries back to (B, L, d_model) token positions."""
        if block_states.ndim != 3:
            raise ValueError(
                f"block_states must be 3D (B, N_blocks, d_model), got shape {tuple(block_states.shape)}"
            )
        if block_states.shape[0] != batch_size or block_states.shape[2] != self.d_model:
            raise ValueError(
                f"block_states shape {tuple(block_states.shape)} incompatible with ({batch_size}, *, {self.d_model})"
            )
        n_blocks = block_states.shape[1]
        if n_blocks < 1:
            raise ValueError("block_states must contain at least one block")

        projected = self.block_proj(block_states)
        expected_blocks = math.ceil(seq_len / self.block_window_size)
        token_idx = torch.arange(seq_len, device=block_states.device, dtype=torch.long)
        if n_blocks == expected_blocks:
            block_idx = torch.div(token_idx, self.block_window_size, rounding_mode="floor")
        else:
            block_idx = torch.div(token_idx * n_blocks, seq_len, rounding_mode="floor")
        block_idx = block_idx.clamp(0, n_blocks - 1)
        return projected[:, block_idx, :]

    def _pool_windows(
        self,
        emission_logits: Tensor,
        positions_cm: Tensor | None,
        chrom_ids: Tensor | None,
    ) -> tuple[Tensor, Tensor | None, Tensor | None, Tensor]:
        """Pool (B, L, K) emissions into windows of size `lai_window_size`."""
        batch_size, seq_len, n_pops = emission_logits.shape
        win = self.lai_window_size
        if win == 1 or seq_len <= 1:
            token_to_win = torch.arange(seq_len, device=emission_logits.device, dtype=torch.long)
            return emission_logits.float(), positions_cm, chrom_ids, token_to_win

        n_windows = math.ceil(seq_len / win)
        pad_len = n_windows * win - seq_len
        emissions_fp32 = emission_logits.float()
        if pad_len > 0:
            emissions_fp32 = nnf.pad(emissions_fp32, (0, 0, 0, pad_len), value=0.0)
            valid_mask = torch.cat(
                (
                    torch.ones(seq_len, device=emission_logits.device, dtype=torch.float32),
                    torch.zeros(pad_len, device=emission_logits.device, dtype=torch.float32),
                )
            )
        else:
            valid_mask = torch.ones(seq_len, device=emission_logits.device, dtype=torch.float32)

        window_sum = emissions_fp32.view(batch_size, n_windows, win, n_pops).sum(dim=2)
        counts = valid_mask.view(1, n_windows, win, 1).sum(dim=2).clamp_min(1.0)
        window_emissions = window_sum / counts

        win_cm: Tensor | None = None
        if positions_cm is not None:
            cm_fp32 = positions_cm.float()
            if pad_len > 0:
                last_cm = cm_fp32[:, -1:].expand(batch_size, pad_len)
                cm_fp32 = torch.cat((cm_fp32, last_cm), dim=1)
            win_cm = cm_fp32.view(batch_size, n_windows, win).mean(dim=2)

        win_chrom: Tensor | None = None
        if chrom_ids is not None:
            padded_chrom = (
                torch.cat((chrom_ids, chrom_ids[:, -1:].expand(batch_size, pad_len)), dim=1)
                if pad_len > 0
                else chrom_ids
            )
            win_chrom = padded_chrom.view(batch_size, n_windows, win)[:, :, 0]

        token_to_win = torch.div(
            torch.arange(seq_len, device=emission_logits.device, dtype=torch.long),
            win,
            rounding_mode="floor",
        )
        return window_emissions, win_cm, win_chrom, token_to_win

    def _forward_backward_log_posteriors(
        self,
        window_emissions: Tensor,
        win_cm: Tensor | None,
        win_chrom: Tensor | None,
    ) -> Tensor:
        """Run parallel log-space forward-backward smoothing over (B, W, K) emissions."""
        batch_size, n_windows, n_pops = window_emissions.shape
        if n_windows <= 1:
            return nnf.log_softmax(window_emissions, dim=-1)

        base_log_trans = nnf.log_softmax(self.transition_logits, dim=-1)  # (K, K)
        step_trans = (
            base_log_trans.unsqueeze(0)
            .unsqueeze(0)
            .expand(batch_size, n_windows - 1, n_pops, n_pops)
        )

        if win_cm is not None:
            delta_cm = (win_cm[:, 1:] - win_cm[:, :-1]).clamp_min(0.0)
            recomb_scale = nnf.softplus(self.raw_recomb_scale)
            stay_boost = recomb_scale * torch.exp(-delta_cm)
            eye = torch.eye(n_pops, device=window_emissions.device, dtype=torch.float32)
            modulated = base_log_trans.unsqueeze(0).unsqueeze(0) + stay_boost.unsqueeze(
                -1
            ).unsqueeze(-1) * eye.unsqueeze(0).unsqueeze(0)
            step_trans = nnf.log_softmax(modulated, dim=-1)

        if win_chrom is not None:
            same_chrom = (win_chrom[:, 1:] == win_chrom[:, :-1]).unsqueeze(-1).unsqueeze(-1)
            uniform = torch.full_like(step_trans, -math.log(n_pops))
            step_trans = torch.where(same_chrom, step_trans, uniform)

        # Pairwise log-potential M_t[i, j] = T_t[i, j] + e_t[j] for t = 1..W-1
        step_mats = step_trans + window_emissions[:, 1:, :].unsqueeze(-2)

        # Forward inclusive prefix products P_t = M_1 * ... * M_t -> alpha_t
        prefix_mats = _hillis_steele_log_scan(step_mats)
        alpha_rest = torch.logsumexp(
            window_emissions[:, :1, :].unsqueeze(-1) + prefix_mats,
            dim=-2,
        )
        log_alpha = torch.cat((window_emissions[:, :1, :], alpha_rest), dim=1)
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-1, keepdim=True)

        # Backward inclusive suffix products Q_t = M_{t+1} * ... * M_{W-1} -> beta_t
        reversed_transposed = step_mats.flip(dims=(1,)).transpose(-2, -1)
        suffix_rev = _hillis_steele_log_scan(reversed_transposed)
        suffix_mats = suffix_rev.transpose(-2, -1).flip(dims=(1,))
        beta_init = torch.logsumexp(suffix_mats, dim=-1)
        beta_last = torch.zeros(
            (batch_size, 1, n_pops),
            device=window_emissions.device,
            dtype=torch.float32,
        )
        log_beta = torch.cat((beta_init, beta_last), dim=1)
        log_beta = log_beta - torch.logsumexp(log_beta, dim=-1, keepdim=True)

        return nnf.log_softmax(log_alpha + log_beta, dim=-1)

    def forward(
        self,
        token_states: Tensor,
        *,
        block_states: Tensor | None = None,
        positions_cm: Tensor | None = None,
        chrom_ids: Tensor | None = None,
        use_smoother: bool = True,
    ) -> LocalAncestryOutput:
        """Compute per-locus emission logits and differentiable HMM-smoothed posteriors."""
        batch_size, seq_len = _validate_token_states(token_states, self.d_model)
        if positions_cm is not None and positions_cm.shape != (batch_size, seq_len):
            raise ValueError(
                f"positions_cm shape {tuple(positions_cm.shape)} != ({batch_size}, {seq_len})"
            )
        if chrom_ids is not None and chrom_ids.shape != (batch_size, seq_len):
            raise ValueError(
                f"chrom_ids shape {tuple(chrom_ids.shape)} != ({batch_size}, {seq_len})"
            )

        combined = self.token_norm(token_states)
        if block_states is not None:
            combined = combined + self._expand_block_states(block_states, batch_size, seq_len)

        emission_logits = self.emission_net(combined)
        window_emissions, win_cm, win_chrom, token_to_win = self._pool_windows(
            emission_logits, positions_cm, chrom_ids
        )

        if use_smoother:
            window_log_post = self._forward_backward_log_posteriors(
                window_emissions, win_cm, win_chrom
            )
            window_log_emit = nnf.log_softmax(window_emissions, dim=-1)
            contextual_delta = (window_log_post - window_log_emit)[:, token_to_win, :]
            smoothed_logits = nnf.log_softmax(emission_logits.float() + contextual_delta, dim=-1)
            window_posteriors = window_log_post.exp()
        else:
            smoothed_logits = nnf.log_softmax(emission_logits.float(), dim=-1)
            window_posteriors = nnf.softmax(window_emissions, dim=-1)

        posteriors = smoothed_logits.exp()
        return LocalAncestryOutput(
            emission_logits=emission_logits,
            smoothed_logits=smoothed_logits,
            posteriors=posteriors,
            window_posteriors=window_posteriors,
        )

    def compute_loss(
        self,
        output: LocalAncestryOutput,
        targets: Tensor,
        *,
        mask: Tensor | None = None,
    ) -> Tensor:
        """Compute cross-entropy over (B, L) or diploid (B, L, 2) ancestry labels."""
        batch_size, seq_len, n_pops = output.smoothed_logits.shape
        if targets.is_floating_point() or targets.dtype == torch.bool:
            raise ValueError(f"local ancestry targets must have integer dtype, got {targets.dtype}")

        logits_fp32 = output.smoothed_logits
        if targets.ndim == 2:
            if targets.shape != (batch_size, seq_len):
                raise ValueError(
                    f"local ancestry targets shape {tuple(targets.shape)} != ({batch_size}, {seq_len})"
                )
            clean = targets.to(dtype=torch.long)
            if mask is not None:
                if mask.shape != (batch_size, seq_len):
                    raise ValueError(f"mask shape {tuple(mask.shape)} != ({batch_size}, {seq_len})")
                clean = torch.where(mask.bool(), clean, _IGNORE_INDEX)
            return self._nll_or_zero(logits_fp32, clean, n_pops)

        if targets.ndim == 3 and targets.shape == (batch_size, seq_len, 2):
            losses: list[Tensor] = []
            for hap_idx in range(2):
                clean = targets[:, :, hap_idx].to(dtype=torch.long)
                if mask is not None:
                    if mask.shape != (batch_size, seq_len):
                        raise ValueError(
                            f"mask shape {tuple(mask.shape)} != ({batch_size}, {seq_len})"
                        )
                    clean = torch.where(mask.bool(), clean, _IGNORE_INDEX)
                losses.append(self._nll_or_zero(logits_fp32, clean, n_pops))
            return 0.5 * (losses[0] + losses[1])

        raise ValueError(
            f"local ancestry targets must have shape ({batch_size}, {seq_len}) or ({batch_size}, {seq_len}, 2), got {tuple(targets.shape)}"
        )

    @staticmethod
    def _nll_or_zero(log_probs: Tensor, clean_targets: Tensor, n_pops: int) -> Tensor:
        """Compute NLL loss over valid targets or return a differentiable zero."""
        valid = clean_targets != _IGNORE_INDEX
        if not bool(valid.any()):
            return log_probs.sum() * 0.0
        invalid_range = valid & ((clean_targets < 0) | (clean_targets >= n_pops))
        if bool(invalid_range.any()):
            raise ValueError(f"local ancestry labels must be in [0, {n_pops - 1}] or -100")
        return nnf.nll_loss(
            log_probs.reshape(-1, n_pops),
            clean_targets.reshape(-1),
            ignore_index=_IGNORE_INDEX,
        )


class PRSHead(nn.Module):
    """Covariate-conditioned non-linear phenotype/PRS predictor with genotype-only fallback."""

    def __init__(
        self,
        config: GenoformerModelConfig,
        *,
        n_traits: int = 1,
        hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        if n_traits < 1:
            raise ValueError(f"n_traits must be >= 1, got {n_traits}")
        self.d_model = config.d_model
        self.n_covariates = config.n_covariates
        self.n_traits = n_traits

        resolved_hidden = config.d_model if hidden_dim is None else hidden_dim
        if resolved_hidden < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {resolved_hidden}")
        head_hidden = max(1, resolved_hidden // 2)

        self.genotype_norm = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.block_attn_score = nn.Linear(config.d_model, 1)
        self.block_proj = nn.Linear(config.d_model, config.d_model)
        self.genotype_trunk = nn.Sequential(
            nn.Linear(config.d_model, resolved_hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(resolved_hidden, config.d_model),
        )
        self.prediction_head = nn.Sequential(
            nn.LayerNorm(config.d_model, eps=config.layer_norm_eps),
            nn.Linear(config.d_model, head_hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(head_hidden, n_traits),
        )

        self.covariate_film: nn.Sequential | None
        if self.n_covariates > 0:
            self.covariate_film = nn.Sequential(
                nn.LayerNorm(self.n_covariates, eps=config.layer_norm_eps),
                nn.Linear(self.n_covariates, resolved_hidden),
                nn.GELU(),
                nn.Linear(resolved_hidden, 2 * config.d_model),
            )
        else:
            self.covariate_film = None

    def forward(
        self,
        genome_embedding: Tensor,
        covariates: Tensor | None = None,
        *,
        block_states: Tensor | None = None,
        block_mask: Tensor | None = None,
    ) -> PRSOutput:
        """Predict phenotype/PRS scores, conditioning on block states and covariates when supplied."""
        batch_size = _validate_genome_embedding(genome_embedding, self.d_model)
        geno_input = genome_embedding
        if block_states is not None:
            if (
                block_states.ndim != 3
                or block_states.shape[0] != batch_size
                or block_states.shape[2] != self.d_model
            ):
                raise ValueError(
                    "block_states must have shape "
                    f"({batch_size}, N_blocks, {self.d_model}), got {tuple(block_states.shape)}"
                )
            scores = self.block_attn_score(block_states).squeeze(-1)
            if block_mask is not None:
                if block_mask.shape != block_states.shape[:2]:
                    raise ValueError(
                        f"block_mask must match {tuple(block_states.shape[:2])}, got {tuple(block_mask.shape)}"
                    )
                scores = scores.masked_fill(~block_mask.to(torch.bool), -1e9)
            weights = nnf.softmax(scores, dim=-1).unsqueeze(-1)
            pooled_blocks = (weights * block_states).sum(dim=1)
            geno_input = geno_input + self.block_proj(self.genotype_norm(pooled_blocks))
        geno_repr = geno_input + self.genotype_trunk(self.genotype_norm(geno_input))
        genotype_only_pred = self.prediction_head(geno_repr)

        if covariates is None:
            return PRSOutput(
                prediction=genotype_only_pred,
                genotype_only_prediction=genotype_only_pred,
                used_covariates=False,
            )

        if self.n_covariates == 0 or self.covariate_film is None:
            raise ValueError("covariates provided but config.n_covariates == 0")
        if covariates.shape != (batch_size, self.n_covariates):
            raise ValueError(
                f"covariates shape {tuple(covariates.shape)} != ({batch_size}, {self.n_covariates})"
            )
        if not bool(torch.isfinite(covariates).all()):
            raise ValueError("covariates must contain only finite values")

        film_params = self.covariate_film(covariates.to(dtype=geno_repr.dtype))
        gamma, beta = film_params.chunk(2, dim=-1)
        modulated = geno_repr * (1.0 + torch.tanh(gamma)) + beta
        conditioned_pred = self.prediction_head(modulated)
        return PRSOutput(
            prediction=conditioned_pred,
            genotype_only_prediction=genotype_only_pred,
            used_covariates=True,
        )

    def compute_loss(self, output: PRSOutput, targets: Tensor) -> Tensor:
        """Compute Smooth-L1 regression loss over phenotype targets."""
        batch_size, n_traits = output.prediction.shape
        if targets.ndim == 1 and n_traits == 1:
            if targets.shape != (batch_size,):
                raise ValueError(
                    f"1D phenotype targets must have shape ({batch_size},), got {tuple(targets.shape)}"
                )
            aligned = targets.unsqueeze(-1).to(dtype=torch.float32)
        elif targets.ndim == 2:
            if targets.shape != (batch_size, n_traits):
                raise ValueError(
                    f"phenotype targets shape {tuple(targets.shape)} != ({batch_size}, {n_traits})"
                )
            aligned = targets.to(dtype=torch.float32)
        else:
            raise ValueError(
                f"phenotype targets shape {tuple(targets.shape)} incompatible with ({batch_size}, {n_traits})"
            )

        if not bool(torch.isfinite(aligned).all()):
            raise ValueError("phenotype targets must contain only finite values")
        primary_loss = nnf.smooth_l1_loss(output.prediction.float(), aligned)
        if output.used_covariates:
            return primary_loss + 0.25 * nnf.smooth_l1_loss(
                output.genotype_only_prediction.float(), aligned
            )
        return primary_loss


class UncertaintyWeightedMultiTaskLoss(nn.Module):
    """Kendall-style homoscedastic uncertainty weighting across active multi-task losses."""

    def __init__(
        self,
        task_names: Sequence[str] = TASK_NAMES,
        *,
        regression_tasks: Sequence[str] = ("prs",),
        log_var_bounds: tuple[float, float] = (-6.0, 6.0),
    ) -> None:
        super().__init__()
        unique_names = tuple(dict.fromkeys(task_names))
        if not unique_names:
            raise ValueError("task_names must contain at least one task")
        low_bound, high_bound = log_var_bounds
        if low_bound >= high_bound:
            raise ValueError(f"log_var_bounds must satisfy low < high, got {log_var_bounds}")
        self.task_names = unique_names
        self.regression_tasks = frozenset(regression_tasks)
        self.log_var_bounds = (low_bound, high_bound)
        self.log_vars = nn.ParameterDict(
            {name: nn.Parameter(torch.zeros((), dtype=torch.float32)) for name in self.task_names}
        )

    def forward(self, task_losses: dict[str, Tensor]) -> MultiTaskLossOutput:
        """Combine active non-empty task losses using learned homoscedastic uncertainty."""
        if not task_losses:
            raise ValueError("task_losses must contain at least one active task")

        low_bound, high_bound = self.log_var_bounds
        weighted_losses: dict[str, Tensor] = {}
        task_weights: dict[str, Tensor] = {}
        total_loss: Tensor | None = None

        for name, raw_loss in task_losses.items():
            if name not in self.log_vars:
                raise KeyError(f"Unknown task {name!r}; expected one of {self.task_names}")
            loss_fp32 = raw_loss.float()
            if not bool(torch.isfinite(loss_fp32).all()):
                raise ValueError(f"Task {name!r} produced non-finite loss")

            log_var = self.log_vars[name].clamp(low_bound, high_bound)
            sigma = torch.exp(0.5 * log_var)
            scale = 0.5 if name in self.regression_tasks else 1.0
            inv_var = torch.exp(-log_var)
            # Liebel-Koerner stabilized Kendall regularization keeps total loss strictly >= 0.
            weighted = scale * inv_var * loss_fp32 + torch.log1p(sigma)

            weighted_losses[name] = weighted
            task_weights[name] = scale * inv_var.detach()
            total_loss = weighted if total_loss is None else total_loss + weighted

        if total_loss is None:  # pragma: no cover - guarded by non-empty check
            raise RuntimeError("Failed to accumulate multi-task loss")

        return MultiTaskLossOutput(
            total_loss=total_loss,
            task_losses={k: v.detach() for k, v in task_losses.items()},
            weighted_losses=weighted_losses,
            task_weights=task_weights,
        )


class MultiTaskHeads(nn.Module):
    """Unified module hosting all five Genoformer single-genome downstream heads."""

    def __init__(
        self,
        config: GenoformerModelConfig,
        *,
        n_prs_traits: int = 1,
        lai_window_size: int = 64,
        logger: StructuredLogger | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.logger = StructuredLogger("genoformer.model.heads") if logger is None else logger
        self.imputation = ImputationHead(config)
        self.phasing = PhasingHead(config)
        self.global_ancestry = GlobalAncestryHead(config)
        self.local_ancestry = LocalAncestryHead(config, lai_window_size=lai_window_size)
        self.prs = PRSHead(config, n_traits=n_prs_traits)
        self.loss_balancer = UncertaintyWeightedMultiTaskLoss()

    def forward(
        self,
        backbone_output: BackboneOutputLike,
        *,
        covariates: Tensor | None = None,
        positions_cm: Tensor | None = None,
        chrom_ids: Tensor | None = None,
        use_lai_smoother: bool = True,
    ) -> MultiTaskOutputs:
        """Run all five task heads over `BackboneOutput` representations."""
        token_states = backbone_output.token_states
        block_states = backbone_output.block_states
        genome_embedding = backbone_output.genome_embedding

        return MultiTaskOutputs(
            imputation_logits=self.imputation(token_states),
            phasing_logits=self.phasing(token_states),
            global_ancestry=self.global_ancestry(genome_embedding),
            local_ancestry=self.local_ancestry(
                token_states,
                block_states=block_states,
                positions_cm=positions_cm,
                chrom_ids=chrom_ids,
                use_smoother=use_lai_smoother,
            ),
            prs=self.prs(genome_embedding, covariates=covariates, block_states=block_states),
        )

    def compute_loss(
        self,
        outputs: MultiTaskOutputs,
        targets: MultiTaskTargets,
    ) -> MultiTaskLossOutput:
        """Compute active task losses and aggregate them via uncertainty weighting."""
        active_losses: dict[str, Tensor] = {}
        if targets.imputation_dosage is not None:
            active_losses["imputation"] = self.imputation.compute_loss(
                outputs.imputation_logits,
                targets.imputation_dosage,
                mask=targets.imputation_mask,
            )
        if targets.phasing_orientation is not None:
            active_losses["phasing"] = self.phasing.compute_loss(
                outputs.phasing_logits,
                targets.phasing_orientation,
            )
        if targets.global_ancestry is not None:
            active_losses["global_ancestry"] = self.global_ancestry.compute_loss(
                outputs.global_ancestry,
                targets.global_ancestry,
            )
        if targets.local_ancestry is not None:
            active_losses["local_ancestry"] = self.local_ancestry.compute_loss(
                outputs.local_ancestry,
                targets.local_ancestry,
            )
        if targets.phenotype is not None:
            active_losses["prs"] = self.prs.compute_loss(
                outputs.prs,
                targets.phenotype,
            )
        return self.loss_balancer(active_losses)


__all__ = [
    "DEFAULT_ANCESTRY_LABELS",
    "TASK_NAMES",
    "BackboneOutputLike",
    "GlobalAncestryHead",
    "GlobalAncestryOutput",
    "ImputationHead",
    "LocalAncestryHead",
    "LocalAncestryOutput",
    "MultiTaskHeads",
    "MultiTaskLossOutput",
    "MultiTaskOutputs",
    "MultiTaskTargets",
    "PRSHead",
    "PRSOutput",
    "PhasingHead",
    "UncertaintyWeightedMultiTaskLoss",
    "ancestry_labels_for_count",
]

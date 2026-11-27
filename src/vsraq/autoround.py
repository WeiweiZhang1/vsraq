"""External AutoRound plugin.

The adapter targets AutoRound's public algorithm registry. It deliberately
keeps all VSRAQ math outside AutoRound so the objective remains independently
testable. Use the AutoRound revision pinned by the packed extra. Its internal
block loop has no loss callback, so this subclass owns the optimization-loop delta.
"""

from __future__ import annotations

import copy
import time
from contextlib import ExitStack, contextmanager
from typing import Any

import torch

from .config import VSRAQConfig as LossConfig
from .config_io import write_json
from .losses import VSRAQLoss
from .routers import RouterCapture, discover_routers, infer_top_k

OBJECTIVE_MODES = ("baseline", "topk", "value", "structure", "vsraq")

try:
    from auto_round.algorithms.quantization.sign_round.config import SignRoundConfig
    from auto_round.algorithms.quantization.sign_round.quantizer import SignRoundQuantizer
    from auto_round.algorithms.registry import register_algorithm, register_pipeline_member
    from auto_round.compressors.utils import IndexSampler, collect_best_params
    from auto_round.utils import set_amax_for_all_moe_layers
    from auto_round.utils.device import clear_memory_if_reached_threshold
    from auto_round.utils.device_manager import device_manager
    from auto_round.utils.distributed import setup_ddp_if_needed_
    from auto_round.wrapper import unwrapper_block
except ImportError as exc:  # pragma: no cover - optional dependency
    SignRoundConfig = object  # type: ignore[assignment,misc]
    SignRoundQuantizer = object  # type: ignore[assignment,misc]
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


class VSRAQAutoRoundConfig(SignRoundConfig):  # type: ignore[misc]
    """AutoRound algorithm configuration carrying VSRAQ hyperparameters."""

    def __init__(
        self,
        *,
        vsraq: LossConfig | dict[str, Any] | None = None,
        mode: str = "vsraq",
        progress_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        if _IMPORT_ERROR is not None:  # pragma: no cover
            raise ImportError("Install vsraq[quantize] to use AutoRound integration") from _IMPORT_ERROR
        super().__init__(**kwargs)
        self.vsraq = vsraq if isinstance(vsraq, LossConfig) else LossConfig.from_dict(vsraq)
        if mode not in OBJECTIVE_MODES:
            raise ValueError(f"mode must be one of {OBJECTIVE_MODES}")
        self.mode = mode
        self.progress_path = progress_path


if _IMPORT_ERROR is None:
    register_algorithm(
        "vsraq",
        aliases=("vsraq",),
        config_factory=VSRAQAutoRoundConfig,
        summary="AutoRound with Value-and-Structure Routing Alignment.",
    )


@register_pipeline_member(VSRAQAutoRoundConfig) if _IMPORT_ERROR is None else (lambda cls: cls)
class VSRAQQuantizer(SignRoundQuantizer):  # type: ignore[misc]
    """SignRound quantizer with reference and differentiable router capture."""

    def __init__(self, config: VSRAQAutoRoundConfig) -> None:
        super().__init__(config)
        self.vsraq_config = config.vsraq
        self.mode = config.mode
        self.router_loss = VSRAQLoss(self._effective_loss_config(), include_value=self.mode != "structure")
        self._reference_router_logits: dict[str, list[torch.Tensor]] = {}
        self._reference_offsets: dict[str, int] = {}
        self.progress_path = config.progress_path
        self._active_block_name = ""
        self._completed_iterations = 0

    def _step(self, *args: Any, **kwargs: Any) -> Any:
        result = super()._step(*args, **kwargs)
        self._completed_iterations += 1
        if self.progress_path and (
            self._completed_iterations == 1 or self._completed_iterations % 25 == 0
            or self._completed_iterations == self.iters
        ):
            write_json(self.progress_path, {
                "phase": "optimizing", "block": self._active_block_name,
                "iteration": self._completed_iterations, "iterations": self.iters, "updated_at": time.time(),
            })
        return result

    def _effective_loss_config(self) -> LossConfig:
        if self.mode not in ("topk", "value"):
            return self.vsraq_config
        values = self.vsraq_config.to_dict()
        values.update(beta_rank=0.0, beta_margin=0.0)
        if self.mode == "topk":
            values["alpha"] = 0.0
        return LossConfig.from_dict(values)

    @contextmanager
    def block_forward_hooks(self, ctx: Any):
        routers = discover_routers(ctx.block, self.vsraq_config.router_patterns)
        if not routers and self.vsraq_config.strict_router_discovery:
            raise ValueError(f"No router modules found in {ctx.block_name}")
        self._reference_router_logits = {name: [] for name in routers}
        self._reference_offsets = {name: 0 for name in routers}
        with ExitStack() as stack:
            base_handles = stack.enter_context(super().block_forward_hooks(ctx))
            capture = stack.enter_context(RouterCapture(routers, detach=True))
            yield [*base_handles, capture]
        # BlockIO performs the reference pass in calibration batches. Split the
        # captured batches so lookup by AutoRound sample index remains exact.
        split_values: dict[str, list[torch.Tensor]] = {}
        for name, chunks in capture.values.items():
            samples: list[torch.Tensor] = []
            for chunk in chunks:
                if chunk.ndim >= 3:
                    samples.extend(part.squeeze(0) for part in chunk.split(1, dim=0))
                elif chunk.ndim == 2 and len(chunks) == ctx.num_samples:
                    samples.append(chunk)
                elif chunk.ndim == 2 and self.batch_size > 1 and chunk.shape[0] % self.batch_size == 0:
                    tokens_per_sample = chunk.shape[0] // self.batch_size
                    samples.extend(chunk.split(tokens_per_sample, dim=0))
                else:
                    samples.append(chunk)
            split_values[name] = samples
        self._reference_router_logits = split_values
        if routers and any(len(values) != ctx.num_samples for values in split_values.values()):
            counts = {name: len(values) for name, values in split_values.items()}
            raise RuntimeError(
                f"Could not split router reference outputs into {ctx.num_samples} calibration samples: {counts}. "
                "Use run.batch_size=1 or add a model-specific router adapter."
            )

    def _router_term(
        self,
        quantized: dict[str, torch.Tensor],
        indices: torch.Tensor,
        top_k: int,
        token_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        terms = []
        diagnostics: dict[str, float] = {}
        for name, logits in quantized.items():
            qflat = logits.reshape(-1, logits.shape[-1])
            reference = self._reference_for_indices(name, indices, logits).to(qflat.device)
            mask = token_mask.reshape(-1) if token_mask is not None else None
            breakdown = self.router_loss(qflat, reference, top_k=top_k, token_mask=mask)
            terms.append(breakdown.total)
            diagnostics.update({f"{name}/{key}": value for key, value in breakdown.detached().items()})
        if not terms:
            raise RuntimeError("Router capture was empty during the quantized block forward")
        return torch.stack(terms).mean(), diagnostics

    def _reference_for_indices(self, name: str, indices: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        chunks = self._reference_router_logits[name]
        if max(int(index) for index in indices) >= len(chunks):
            raise RuntimeError(
                f"Router reference cache for {name} has {len(chunks)} samples but index {max(int(i) for i in indices)} "
                "was requested. Set run.batch_size=1 for remote model code that flattens batch and sequence dimensions."
            )
        selected = [chunks[int(index)].reshape(-1, chunks[int(index)].shape[-1]) for index in indices]
        reference = torch.cat(selected, dim=0)
        expected = logits.reshape(-1, logits.shape[-1]).shape[0]
        if reference.shape[0] != expected:
            raise RuntimeError(
                f"Router token count mismatch for {name}: reference={reference.shape[0]}, quantized={expected}. "
                "Use a calibration batch size that preserves one captured chunk per sample."
            )
        return reference

    def quantize_block(self, ctx: Any) -> dict:
        """AutoRound block optimization with VSRAQ added to reconstruction loss."""
        self._active_block_name = ctx.block_name
        self._completed_iterations = 0
        routers = discover_routers(ctx.block, self.vsraq_config.router_patterns)
        if self.mode == "baseline" or not routers:
            return super().quantize_block(ctx)
        block = ctx.block
        device = device_manager.device
        loss_device = ctx.loss_device
        quantized_names, unquantized_names = self.wrapper_block(
            block,
            self.enable_minmax_tuning,
            self.enable_norm_bias_tuning,
            enable_torch_compile=self.compress_context.enable_torch_compile,
            device=device,
        )
        round_params, minmax_params = [], []
        for module in block.modules():
            if hasattr(module, "orig_layer"):
                for key, parameter in module.params.items():
                    (minmax_params if "min" in key or "max" in key else round_params).append(parameter)
        if not round_params and not minmax_params:
            unwrapper_block(block, {})
            return {}
        params: Any = round_params
        if self.enable_minmax_tuning:
            params = [{"params": round_params}, {"params": minmax_params, "lr": torch.tensor(self.minmax_lr)}]
        extra_kwargs = {} if self.momentum is None else {"momentum": self.momentum}
        optimizer = self.optimizer(params, lr=torch.tensor(self.lr), weight_decay=0, **extra_kwargs)
        scheduler = (
            torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.0, total_iters=self.iters)
            if self.lr_scheduler is None
            else copy.deepcopy(self.lr_scheduler)
        )
        mse = torch.nn.MSELoss(reduction="sum" if self.gradient_accumulate_steps != 1 else "mean").to(device)
        scaler = self._get_scaler()
        global_bs = min(ctx.num_samples, self.batch_size * self.gradient_accumulate_steps)
        sampler = IndexSampler(ctx.num_samples, global_bs)
        block, sync_gradients = setup_ddp_if_needed_(self, block, device_manager.device_list)
        best_loss = float("inf")
        best_params: dict[str, Any] = {}
        last_best_iter = 0
        initial_loss = None
        top_k = infer_top_k(block, self.vsraq_config.top_k)

        for iteration in range(self.iters):
            total_loss = 0.0
            global_indices = sampler.next_batch()
            for start in range(0, len(global_indices), self.batch_size):
                indices = global_indices[start : start + self.batch_size]
                ref_output = ctx.get_reference_outputs(indices, device=loss_device)
                capture = RouterCapture(discover_routers(block, self.vsraq_config.router_patterns), detach=False)
                with capture:
                    pred_output = ctx.forward_block_batch(indices, device=device, cache_device=loss_device)
                recon = self._get_loss(pred_output, ref_output, indices, mse, device)
                token_mask = None
                if self.attention_mask:
                    token_mask = torch.cat([self.attention_mask[int(index)] for index in indices], dim=0).to(device)
                router, _ = self._router_term(capture.require_single(), indices, top_k, token_mask)
                loss = recon + router.to(recon.device)
                total_loss += float(loss.detach().cpu())
                if ctx.mid_iter_mem_check:
                    clear_memory_if_reached_threshold(threshold=0.5, device_list=device_manager.device_list)
                self._scale_loss_and_backward(scaler, loss)
            if initial_loss is None:
                initial_loss = total_loss
            if total_loss < best_loss:
                best_loss = total_loss
                best_params = collect_best_params(block, self.compress_context.cache_device)
                last_best_iter = iteration
            sync_gradients()
            self._step(scaler, optimizer, scheduler)
            if 0 < self.dynamic_max_gap <= iteration - last_best_iter:
                break

        self.compress_context.clear_memory()
        with torch.no_grad():
            unwrapper_block(block, best_params)
        if self.config.is_act_nv_fp:
            set_amax_for_all_moe_layers(block, attr_name="orig_layer.act_max")
        from auto_round.logger import logger

        logger.infoclean(
            f"quantized {len(quantized_names)}/{len(quantized_names) + len(unquantized_names)} layers, "
            f"VSRAQ loss {initial_loss:.6f} -> {best_loss:.6f}"
        )
        return best_params


def ensure_registered() -> None:
    """Import-time registration helper used by the CLI."""
    if _IMPORT_ERROR is not None:
        raise ImportError("AutoRound is unavailable; install vsraq[quantize]") from _IMPORT_ERROR

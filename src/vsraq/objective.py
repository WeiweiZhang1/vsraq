"""Select the historical experiment objective or native AutoRound SignRound."""

import inspect

from .config import VSRAQConfig


def build_objective(config, method, *, progress_path=None):
    settings = VSRAQConfig.from_dict(config.get("vsraq"))
    common = {"iters": config["iters"], "gradient_accumulate_steps": 1, "enable_quanted_input": False}
    backend = config.get("objective_backend", "legacy")
    if backend == "legacy":
        from .autoround import VSRAQAutoRoundConfig

        return VSRAQAutoRoundConfig(
            mode=method, vsraq=settings, progress_path=progress_path, **common,
        )
    if backend != "native":
        raise ValueError(f"Unknown objective_backend: {backend}")
    if method not in ("baseline", "vsraq"):
        raise ValueError("The native backend supports baseline and vsraq; use legacy for research controls.")
    if config.get("compile_quantization"):
        raise ValueError("Use compile_quantization: false for both methods of a matched native comparison.")
    from auto_round.algorithms.quantization.sign_round.config import SignRoundConfig

    if "vsraq_lambda" not in inspect.signature(SignRoundConfig).parameters:
        raise RuntimeError("The imported AutoRound checkout lacks native SignRound VSRAQ support.")
    if method == "vsraq":
        defaults = VSRAQConfig()
        for field in ("boundary_experts", "alpha", "gamma", "epsilon_weight", "rank_margin", "beta_rank", "beta_margin"):
            if getattr(settings, field) != getattr(defaults, field):
                raise ValueError(f"The native backend requires the standard VSRAQ value for {field}.")
    return SignRoundConfig(vsraq_lambda=settings.lambda_router if method == "vsraq" else None, **common)


def validate_top_k(config, model):
    if config.get("objective_backend") == "native":
        requested = (config.get("vsraq") or {}).get("top_k")
        if requested is not None:
            text = getattr(model.config, "get_text_config", lambda: model.config)()
            actual = getattr(text, "num_experts_per_tok", None)
            if requested != actual:
                raise ValueError(
                    f"Native SignRound requires a Qwen MoE model with routed top-k {requested}; found {actual}."
                )

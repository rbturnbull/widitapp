from collections import OrderedDict
import logging
import math
import os
import signal
import threading
from glob import glob
from copy import deepcopy
from time import time
from typing import Any, Callable, Optional, Dict
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from accelerate import Accelerator
from rich.progress import track
from widit import WiDiT
try:
    import wandb  # optional
except Exception:
    wandb = None

from .diffusion import create_diffusion


def create_logger(logging_dir: str):
    logger = logging.getLogger("train")
    logger.setLevel(logging.INFO)
    # Prevent duplicate handlers
    if not logger.handlers:
        fmt = logging.Formatter("[%(asctime)s] %(message)s", "%Y-%m-%d %H:%M:%S")
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        fh = logging.FileHandler(f"{logging_dir}/log.txt")
        fh.setFormatter(fmt)
        logger.addHandler(sh)
        logger.addHandler(fh)
    return logger


def get_state_dict_for_saving(model):
    return model.module.state_dict() if hasattr(model, "module") else model.state_dict()


def build_loss_fn(loss_fn: str | torch.nn.Module):
    if isinstance(loss_fn, torch.nn.Module):
        return loss_fn
    name = loss_fn.lower()
    if name in {"mse", "l2"}:
        return torch.nn.MSELoss(reduction="mean")
    if name in {"smoothl1", "huber"}:
        return torch.nn.SmoothL1Loss(reduction="mean")
    raise ValueError(f"Unknown loss_fn '{loss_fn}'. Expected 'mse' or 'smoothl1'.")


def build_val_log_payload(
    val_loss: float | Dict[str, float],
    *,
    use_diffusion: bool,
    epoch: int,
    train_steps: int,
) -> tuple[float, Dict[str, float]]:
    val_loss_value = val_loss.get("loss", float("nan")) if isinstance(val_loss, dict) else val_loss
    payload = {"val/loss": val_loss_value, "epoch": epoch, "global_step": train_steps}
    if isinstance(val_loss, dict):
        payload.update({f"val/{name}": value for name, value in val_loss.items()})
    return val_loss_value, payload


def is_loss_finite(
    loss: torch.Tensor,
    accelerator: Accelerator,
) -> bool:
    local_is_finite = torch.isfinite(loss.detach()).all().to(device=accelerator.device, dtype=torch.float32)
    return accelerator.reduce(local_is_finite, reduction="mean").item() == 1.0


def loss_value_for_logging(loss: torch.Tensor) -> float:
    return loss.detach().item() if loss.detach().numel() == 1 else float("nan")


def is_finite_tensor(
    tensor: torch.Tensor,
    accelerator: Accelerator,
) -> bool:
    local_is_finite = torch.isfinite(tensor.detach()).all().to(device=accelerator.device, dtype=torch.float32)
    return accelerator.reduce(local_is_finite, reduction="mean").item() == 1.0


def is_cuda_out_of_memory(error: BaseException) -> bool:
    out_of_memory_error = getattr(torch, "OutOfMemoryError", None)
    if out_of_memory_error is not None and isinstance(error, out_of_memory_error):
        return True
    message = str(error).lower()
    return isinstance(error, RuntimeError) and "cuda" in message and "out of memory" in message


def tensor_info_for_logging(tensor: torch.Tensor) -> str:
    return f"shape={tuple(tensor.shape)}, dtype={tensor.dtype}, device={tensor.device}"


def cuda_is_available() -> bool:
    # Indirection so tests can simulate a GPU host without patching torch.cuda
    # globally, which makes torch internals attempt real CUDA initialisation.
    return torch.cuda.is_available()


def clear_after_cuda_oom(optimizer: torch.optim.Optimizer):
    optimizer.zero_grad(set_to_none=True)
    if cuda_is_available():
        torch.cuda.empty_cache()


FP16_MAX = 65504.0


def _autocast_context(accelerator, autocast: bool, compute: Callable[[], torch.Tensor]) -> torch.Tensor:
    """``compute()`` with the accelerator's mixed precision (``autocast``) or in fp32 with fp32 inputs."""
    if autocast:
        with accelerator.autocast():
            return compute()
    return _run_in_fp32(compute)


def _run_in_fp32(compute: Callable[[], torch.Tensor]) -> torch.Tensor:
    defaults = compute.__defaults__ or ()
    as_fp32 = tuple(v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v for v in defaults)
    return compute(*as_fp32)


def capture_rng_state() -> Dict[str, Any]:
    """The CPU and CUDA random states, so a training step can be replayed with the same noise."""
    state = {"cpu": torch.get_rng_state()}
    if cuda_is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Dict[str, Any]):
    torch.set_rng_state(state["cpu"])
    if "cuda" in state and cuda_is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def tensor_stats(tensor: torch.Tensor) -> str:
    values = tensor.detach().float()
    finite = torch.isfinite(values)
    n_bad = int((~finite).sum())
    good = values[finite]
    if good.numel() == 0:
        return f"shape={tuple(tensor.shape)}, all {n_bad} values non-finite"
    return (
        f"shape={tuple(tensor.shape)}, min={good.min().item():.4g}, max={good.max().item():.4g}, "
        f"mean={good.mean().item():.4g}, std={good.std().item() if good.numel() > 1 else 0.0:.4g}, "
        f"non-finite={n_bad}"
    )


def _first_tensor(value):
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (list, tuple)):
        for item in value:
            found = _first_tensor(item)
            if found is not None:
                return found
    if isinstance(value, dict):
        for item in value.values():
            found = _first_tensor(item)
            if found is not None:
                return found
    return None


def trace_activations(model: torch.nn.Module, run_forward: Callable[[], torch.Tensor]) -> Dict[str, Any]:
    """Run ``run_forward`` with a hook on every module of ``model``.

    Returns the loss it gives, the modules in the order they ran with the largest absolute value
    of each one's output, and the first module whose output was non-finite although its inputs
    were finite (where a NaN or an infinity started).
    """
    records = []
    first_bad = None

    def hook(name):
        def fn(module, inputs, output):
            nonlocal first_bad
            out = _first_tensor(output)
            if out is None or not out.is_floating_point():
                return
            out = out.detach()
            finite = bool(torch.isfinite(out).all())
            finite_values = out[torch.isfinite(out)]
            max_abs = finite_values.abs().max().item() if finite_values.numel() else float("nan")
            records.append((name, type(module).__name__, str(out.dtype).replace("torch.", ""), max_abs, finite))
            if not finite and first_bad is None:
                inp = _first_tensor(inputs)
                inputs_finite = inp is None or not inp.is_floating_point() or bool(torch.isfinite(inp).all())
                if inputs_finite:
                    first_bad = (name, type(module).__name__, tensor_stats(inp) if inp is not None else "no tensor input")
        return fn

    handles = [module.register_forward_hook(hook(name or "<model>")) for name, module in model.named_modules()]
    try:
        with torch.no_grad():
            loss = run_forward()
    finally:
        for handle in handles:
            handle.remove()
    return {"loss": loss, "records": records, "first_bad": first_bad}


def diagnose_non_finite_loss(
    model: torch.nn.Module,
    run_forward: Callable[[bool], torch.Tensor],
    rng_state: Dict[str, Any],
    inputs: Dict[str, torch.Tensor],
    dump_path: str | None = None,
    top: int = 8,
) -> list[str]:
    """Find out where a non-finite training loss came from. Returns lines for the log.

    ``run_forward(autocast)`` must compute the per-sample loss of the step again (with the same
    timesteps), and ``rng_state`` is the random state from just before the step, so the replay
    draws the same noise. The step is replayed with mixed precision, as in training, with a hook
    on every module, and then in fp32. ``inputs`` are logged and, with ``dump_path``, saved with the
    model's weights and the random state so the step can be reproduced offline.
    """
    lines = []
    for name, tensor in inputs.items():
        if isinstance(tensor, torch.Tensor):
            lines.append(f"  {name}: {tensor_stats(tensor)}")
    bad_parameters = [name for name, p in model.named_parameters() if not bool(torch.isfinite(p.detach()).all())]
    lines.append(
        f"  non-finite parameters: {len(bad_parameters)}"
        + (f" (first: {', '.join(bad_parameters[:5])})" if bad_parameters else "")
    )

    restore_rng_state(rng_state)
    trace = trace_activations(model, lambda: run_forward(True))
    lines.append(f"  replay with mixed precision: loss per sample = {tensor_stats(trace['loss'])}")
    if trace["first_bad"] is not None:
        name, kind, inp = trace["first_bad"]
        lines.append(f"  first non-finite output: {name} ({kind}), from finite input {inp}")
    elif bool(torch.isfinite(trace["loss"]).all()):
        lines.append("  the replay's loss is finite: the non-finite value did not reproduce")
    else:
        lines.append("  no module output was non-finite: the loss computation itself gave the non-finite value")
    largest = sorted((r for r in trace["records"] if math.isfinite(r[3])), key=lambda r: -r[3])[:top]
    for name, kind, dtype, max_abs, finite in largest:
        flag = " (above the fp16 range)" if dtype == "float16" and max_abs >= FP16_MAX else ""
        lines.append(f"  largest |activation|: {name} ({kind}, {dtype}) = {max_abs:.4g}{flag}")
    n_fp16_near_max = sum(1 for r in trace["records"] if r[2] == "float16" and math.isfinite(r[3]) and r[3] > FP16_MAX / 4)
    if n_fp16_near_max:
        lines.append(f"  {n_fp16_near_max} fp16 outputs are within a factor of 4 of the fp16 maximum ({FP16_MAX:g})")

    restore_rng_state(rng_state)
    with torch.no_grad():
        loss32 = run_forward(False)
    finite32 = bool(torch.isfinite(loss32).all())
    replay_finite = bool(torch.isfinite(trace["loss"]).all())
    if replay_finite:
        verdict = ""
    elif finite32:
        verdict = " -> finite in fp32: a mixed-precision overflow"
    else:
        verdict = " -> also non-finite in fp32"
    lines.append(f"  replay in fp32: loss per sample = {tensor_stats(loss32)}{verdict}")

    if dump_path is not None:
        os.makedirs(os.path.dirname(dump_path), exist_ok=True)
        torch.save(
            {
                "inputs": {k: v.detach().cpu() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()},
                "rng_state": rng_state,
                "model": get_state_dict_for_saving(model),
                "report": lines,
            },
            dump_path,
        )
        lines.append(f"  saved the batch, random state and weights to {dump_path}")
    return lines


@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())
    for name, param in model_params.items():
        name = name.replace("module.", "")
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def requires_grad(model, flag=True):
    for p in model.parameters():
        p.requires_grad = flag


LAST_CHECKPOINT_NAME = "last.pt"


def unwrap(model):
    return model.module if hasattr(model, "module") else model


def save_resume_checkpoint(
    path: str,
    *,
    model: torch.nn.Module,
    ema: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler,
    epoch: int,
    step_in_epoch: int,
    train_steps: int,
    best_val_loss: float,
    best_checkpoint_saved: bool,
    wandb_run_id: str | None,
):
    """Save everything needed to continue training exactly where it stopped.

    ``epoch`` is the epoch to continue in and ``step_in_epoch`` the number of its batches
    already taken; at the end of an epoch they are the next epoch and 0. The file is
    written to a temporary name first and then renamed, so a job killed while saving
    leaves the previous checkpoint intact.
    """
    state = {
        "model": get_state_dict_for_saving(model),
        "ema": get_state_dict_for_saving(ema),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "step_in_epoch": step_in_epoch,
        "train_steps": train_steps,
        "best_val_loss": best_val_loss,
        "best_checkpoint_saved": best_checkpoint_saved,
        "wandb_run_id": wandb_run_id,
    }
    tmp_path = f"{path}.tmp"
    torch.save(state, tmp_path)
    os.replace(tmp_path, path)


def load_resume_checkpoint(path: str, map_location="cpu") -> dict:
    state = torch.load(path, map_location=map_location, weights_only=False)
    missing = {"model", "ema", "optimizer", "epoch", "step_in_epoch", "train_steps"} - set(state)
    if missing:
        raise ValueError(f"{path} is not a resume checkpoint (missing {sorted(missing)}).")
    return state


class StopRequest:
    """Records SIGUSR1 or SIGTERM so training can save a resume checkpoint and stop cleanly.

    Slurm can send SIGUSR1 before the time limit (``#SBATCH --signal=B:USR1@600`` or
    ``--signal=USR1@600``), and sends SIGTERM when a job is cancelled or reaches it.
    """

    SIGNALS = ("SIGUSR1", "SIGTERM")

    def __init__(self):
        self.signal_name = None
        self._previous = {}

    def __bool__(self):
        return self.signal_name is not None

    def _handle(self, signum, frame):
        self.signal_name = signal.Signals(signum).name

    def install(self):
        if threading.current_thread() is not threading.main_thread():
            return self
        for name in self.SIGNALS:
            signum = getattr(signal, name, None)
            if signum is not None:
                self._previous[signum] = signal.signal(signum, self._handle)
        return self

    def restore(self):
        for signum, handler in self._previous.items():
            signal.signal(signum, handler)
        self._previous.clear()


@torch.no_grad()
def _run_validation_loop(
    accelerator: Accelerator,
    model_for_eval: torch.nn.Module,
    diffusion,
    dataloader: DataLoader,
    device: torch.device,
    dtype: torch.dtype,
    use_diffusion: bool,
    criterion: torch.nn.Module,
    extra_criteria: Dict[str, torch.nn.Module] | None = None,
    timestep_seed: int = 42,
    diffusion_loss_fn: torch.nn.Module | None = None,
    should_stop=None,
) -> Dict[str, float] | None:
    """Mean validation loss and metrics over ``dataloader``.

    If ``should_stop`` is given and returns True before a batch, validation stops and returns None.
    """
    model_for_eval.eval()
    for name, metric in (extra_criteria or {}).items():
        if not isinstance(name, str) or not name or name == "loss" or name.startswith("val/"):
            raise ValueError("Metric names must be nonempty, omit 'val/', and cannot be 'loss'.")
        metric.to(device).eval()
    total_loss, total_batches = 0.0, 0
    extra_totals = {name: 0.0 for name in (extra_criteria or {})}
    rng = torch.Generator(device=device).manual_seed(timestep_seed)

    for batch in track(dataloader, total=len(dataloader), description="Validation:"):
        if should_stop is not None and should_stop():
            return None
        if not isinstance(batch, (list, tuple)) or len(batch) not in {2, 3}:
            raise ValueError("Validation dataloader must return (x, target) or (x, target, timestep).")
        x, target = batch[0], batch[1]
        timestep = batch[2] - 1 if len(batch) == 3 else None

        x = x.to(device=device, dtype=dtype, non_blocking=True)
        target = target.to(device=device, dtype=dtype, non_blocking=True)

        extra_losses = {}
        if use_diffusion:
            # Mirror training: model(input=target, conditioned=x)
            t = torch.randint(
                0,
                diffusion.num_timesteps,
                (x.shape[0],),
                device=device,
                generator=rng,
            )
            noise = torch.randn(
                target.shape,
                dtype=target.dtype,
                device=target.device,
                generator=rng,
            )
            loss_dict = diffusion.training_losses(
                model_for_eval,
                target,
                t,
                dict(conditioned=x),
                noise=noise,
                **({"image_loss_fn": diffusion_loss_fn} if diffusion_loss_fn is not None else {}),
                **({"return_pred_xstart": True} if extra_criteria else {}),
            )
            loss = loss_dict["mse" if diffusion_loss_fn is None else "loss"].mean()
            if extra_criteria:
                y = loss_dict["pred_xstart"]
        else:
            y = model_for_eval(x, timestep=timestep)
            loss = criterion(y, target)
        if extra_criteria:
            for name, extra in extra_criteria.items():
                extra_loss = extra(y, target)
                if not isinstance(extra_loss, torch.Tensor) or extra_loss.ndim != 0:
                    raise ValueError(f"Metric '{name}' must return a scalar batch mean tensor.")
                extra_loss = accelerator.reduce(extra_loss, reduction="mean")
                extra_losses[name] = extra_loss

        loss = accelerator.reduce(loss, reduction="mean")
        if not is_loss_finite(loss, accelerator):
            if accelerator.is_main_process:
                logging.getLogger("train").warning(
                    "Skipping non-finite validation batch: "
                    f"loss={loss_value_for_logging(loss)}"
                )
            continue

        total_loss += loss.item()
        for name, extra_loss in extra_losses.items():
            extra_totals[name] += extra_loss.item()
        total_batches += 1

    if total_batches <= 0:
        return {name: float("nan") for name in ("loss", *extra_totals)}

    result = {"loss": total_loss / total_batches}
    for name, total in extra_totals.items():
        result[name] = total / total_batches
    return result


def train(
    model: WiDiT,
    training_dataloader: DataLoader,
    validation_dataloader: DataLoader | None = None,
    results_dir: str = "results",
    epochs: int = 40,
    log_every: int = 10,
    use_diffusion: bool = True,
    loss_fn: str | torch.nn.Module = "mse",
    precision: str = "fp16",
    wandb_logging: bool = False,
    wandb_project: str = "WiDiT",
    run_name: str|None = None,
    learning_rate: float = 1e-4,
    wandb_config: Optional[Dict] = None,
    wandb_log_artifacts: bool = False,
    diffusion_loss_fn: torch.nn.Module | None = None,
    metrics: Dict[str, torch.nn.Module] | None = None,
    resume: bool = False,
    checkpoint_every: int = 0,
    max_consecutive_skips: int = 100,
    max_non_finite_dumps: int = 3,
    max_grad_norm: float = 0.0,
) -> str:
    """Train ``model`` and keep the EMA weights with the best validation loss in ``checkpoints/best.pt``.

    With ``resume=True`` training can be split over several jobs. It keeps a
    ``checkpoints/last.pt`` with the model, EMA, optimizer and gradient-scaler states and the
    position in training, written at the end of every epoch, every ``checkpoint_every``
    optimizer steps (0: only at epoch ends), just before each validation, and when the process
    receives SIGUSR1 or SIGTERM, after which training stops (during validation too, which then
    runs again in full on resuming). If ``last.pt`` exists when training starts, it continues from
    there; an epoch interrupted part way through continues with a newly shuffled order for the
    batches it has left. ``run_name`` is required, so that every job uses the same directory.

    A batch whose loss is not finite is skipped, and the step is replayed to find where the
    non-finite value started (see ``diagnose_non_finite_loss``); the first ``max_non_finite_dumps``
    such batches are saved, with the weights, in ``checkpoints/non-finite-*.pt``. If
    ``max_consecutive_skips`` batches in a row are skipped (non-finite or out of GPU memory),
    training saves ``last.pt`` (with ``resume=True``) and stops with an error, rather than running
    on without learning.

    With ``max_grad_norm > 0`` the gradients are clipped to that total norm before each optimizer
    step, and the mean gradient norm (before clipping) and the share of clipped steps are logged
    with the training loss. A step whose gradient norm is not finite is skipped (with fp16 the
    gradient scaler also skips such steps).

    Returns "completed" when every epoch has run, or "stopped" when a signal stopped training.
    """
    if max_grad_norm < 0:
        raise ValueError("max_grad_norm must be 0 (no clipping) or positive.")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    assert cuda_is_available(), "Training currently requires at least one GPU."

    accelerator = Accelerator(mixed_precision=("no" if precision == "fp32" else precision))
    device = accelerator.device

    dtype_map = {
        "no": torch.float32,
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    train_dtype = dtype_map[precision]

    if resume and not run_name:
        raise ValueError("resume=True needs a run_name, so that every job uses the same results directory.")
    if checkpoint_every < 0:
        raise ValueError("checkpoint_every must be 0 or a positive number of steps.")
    last_path = f"{results_dir}/{run_name}/checkpoints/{LAST_CHECKPOINT_NAME}" if resume else None
    resume_state = None
    if resume and os.path.exists(last_path):
        resume_state = load_resume_checkpoint(last_path)

    # ---- experiment dirs & logger ----
    if accelerator.is_main_process:
        os.makedirs(results_dir, exist_ok=True)
        experiment_index = len(glob(f"{results_dir}/*"))
        model_string_name = model.__class__.__name__
        run_name = run_name or f"{model_string_name}-{experiment_index:02d}"
        experiment_dir = f"{results_dir}/{run_name}"
        checkpoint_dir = f"{experiment_dir}/checkpoints"
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger = create_logger(experiment_dir)
        logger.info(f"Experiment directory: {experiment_dir}")
        if resume_state is not None:
            logger.info(
                f"Resuming from {last_path}: epoch={resume_state['epoch']}, "
                f"step_in_epoch={resume_state['step_in_epoch']}, global_step={resume_state['train_steps']}"
            )
    else:
        logger = logging.getLogger("train")  # no handlers; quiet worker

    if wandb_logging and accelerator.is_main_process:
        if wandb is None:
            logger.warning("wandb=True but package not available. Skipping W&B init.")
        else:
            run_cfg = {
                "precision": precision,
                "use_diffusion": use_diffusion,
                "epochs": epochs,
                "log_every": log_every,
                "loss_fn": loss_fn if isinstance(loss_fn, str) else loss_fn.__class__.__name__,
                "optimizer": "AdamW",
                "lr": learning_rate,
                "weight_decay": 0.0,
                "model": model.__class__.__name__,
                "params": sum(p.numel() for p in model.parameters()),
            }
            if wandb_config:
                run_cfg.update(wandb_config)
            
            wandb_resume = {}
            if resume_state is not None and resume_state.get("wandb_run_id"):
                wandb_resume = dict(id=resume_state["wandb_run_id"], resume="allow")
            wandb.init(project=wandb_project, name=run_name, config=run_cfg, dir=experiment_dir, **wandb_resume)
            # If you want gradients & params logged (can be heavy):
            # wandb.watch(model, log="all", log_freq=log_every)

    if accelerator.is_main_process:
        logger.info(f"Training with precision={precision} (dtype={train_dtype}) on {device}")

    criterion = build_loss_fn(loss_fn).to(device)
    if diffusion_loss_fn is not None:
        diffusion_loss_fn = diffusion_loss_fn.to(device)
    extra_val_criteria = metrics if metrics is not None else ({} if use_diffusion else {
        "mse": torch.nn.MSELoss(reduction="mean"),
        "smoothl1": torch.nn.SmoothL1Loss(reduction="mean"),
    })

    # ---- models ----
    if resume_state is not None:
        # Load the weights before the EMA copy and the optimizer are made: loading can rebuild
        # modules to match the checkpoint (such as WiDiT's output head), and the EMA and the
        # optimizer must hold the model's final parameters.
        model.load_state_dict(resume_state["model"])
    model = model.to(device)
    ema = deepcopy(model).to(device)
    requires_grad(ema, False)

    diffusion = create_diffusion(timestep_respacing="") if use_diffusion else None

    if accelerator.is_main_process:
        n_params = sum(p.numel() for p in model.parameters())
        logger.info(f"WiDiT Parameters: {n_params:,}")
        logger.info(f"Training mode: {'diffusion' if use_diffusion else 'supervised (no diffusion)'}")

    # ---- optimizer ----
    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0)

    if accelerator.is_main_process:
        logger.info(f"Training dataloader: {len(training_dataloader):,} batches/epoch")
        if validation_dataloader is not None:
            logger.info(f"Validation dataloader: {len(validation_dataloader):,} batches/epoch")

    # ---- prepare with Accelerate ----
    update_ema(ema, model, decay=0)
    if resume_state is not None:
        ema.load_state_dict(resume_state["ema"])
        opt.load_state_dict(resume_state["optimizer"])
    model, ema, opt, training_dataloader = accelerator.prepare(model, ema, opt, training_dataloader)
    scaler = getattr(accelerator, "scaler", None)
    if resume_state is not None and scaler is not None and resume_state.get("scaler") is not None:
        scaler.load_state_dict(resume_state["scaler"])
    if validation_dataloader is not None:
        validation_dataloader = accelerator.prepare(validation_dataloader)

    # ---- training loop ----
    train_steps = 0
    log_steps = 0
    running_loss = 0.0
    running_grad_norm = 0.0
    clipped_steps = 0
    start_time = time()
    best_val_loss = float("inf")
    best_checkpoint_saved = False
    start_epoch, start_step_in_epoch = 0, 0
    if resume_state is not None:
        train_steps = resume_state["train_steps"]
        best_val_loss = resume_state.get("best_val_loss", best_val_loss)
        best_checkpoint_saved = resume_state.get("best_checkpoint_saved", False)
        start_epoch, start_step_in_epoch = resume_state["epoch"], resume_state["step_in_epoch"]

    wandb_run_id = None
    if accelerator.is_main_process and wandb_logging and wandb is not None and getattr(wandb, "run", None) is not None:
        wandb_run_id = getattr(wandb.run, "id", None)

    def save_last(epoch_to_continue: int, step_in_epoch_done: int):
        wait = getattr(accelerator, "wait_for_everyone", None)
        if wait is not None:
            wait()
        if accelerator.is_main_process:
            save_resume_checkpoint(
                last_path,
                model=model,
                ema=ema,
                optimizer=opt,
                scaler=scaler,
                epoch=epoch_to_continue,
                step_in_epoch=step_in_epoch_done,
                train_steps=train_steps,
                best_val_loss=best_val_loss,
                best_checkpoint_saved=best_checkpoint_saved,
                wandb_run_id=wandb_run_id,
            )

    stop = StopRequest()
    if resume:
        stop.install()
    status = "completed"
    consecutive_skips = 0
    non_finite_dumps = 0

    def note_skip(epoch: int, step_in_epoch_done: int):
        nonlocal consecutive_skips
        consecutive_skips += 1
        if max_consecutive_skips and consecutive_skips >= max_consecutive_skips:
            if resume:
                save_last(epoch, step_in_epoch_done)
            raise RuntimeError(
                f"{consecutive_skips} training batches in a row were skipped (non-finite or out of GPU memory) "
                f"at epoch={epoch}, step={train_steps + 1}; stopping instead of running on without learning."
            )

    if accelerator.is_main_process:
        if start_epoch >= epochs:
            logger.info(f"Training already finished all {epochs} epoch(s) in {last_path}; nothing to do.")
        else:
            logger.info(f"Training for {epochs} epoch(s)...")

    try:
        for epoch in range(start_epoch, epochs):
            if accelerator.is_main_process:
                logger.info(f"Epoch {epoch}...")

            model.train()
            len_training_dataloader = len(training_dataloader)
            step_in_epoch = start_step_in_epoch if epoch == start_epoch else 0
            if accelerator.is_main_process and 0 < step_in_epoch < len_training_dataloader:
                logger.info(f"Continuing epoch {epoch} with its last {len_training_dataloader - step_in_epoch:,} batches")
            elif accelerator.is_main_process and step_in_epoch >= len_training_dataloader:
                logger.info(f"Training for epoch {epoch} had finished; continuing with its validation")
            remaining_batches = training_dataloader if step_in_epoch < len_training_dataloader else ()
            for batch in track(remaining_batches, total=len(training_dataloader) - step_in_epoch, description="Training:"):
                if stop:
                    save_last(epoch, step_in_epoch)
                    status = "stopped"
                    break
                if step_in_epoch >= len_training_dataloader:
                    break
                step_in_epoch += 1

                # Expect (x, target)
                if not isinstance(batch, (list, tuple)) or len(batch) not in {2, 3}:
                    raise ValueError("Training dataloader must return (x, target) or (x, target, timestep).")
                x, target = batch[0], batch[1]
                timestep = batch[2] - 1 if len(batch) == 3 else None

                x = x.to(device=accelerator.device, dtype=train_dtype, non_blocking=True)
                target = target.to(device=accelerator.device, dtype=train_dtype, non_blocking=True)

                x_is_finite = is_finite_tensor(x, accelerator)
                target_is_finite = is_finite_tensor(target, accelerator)
                if not x_is_finite or not target_is_finite:
                    opt.zero_grad(set_to_none=True)
                    if accelerator.is_main_process:
                        logger.warning(
                            f"Skipping non-finite training batch at epoch={epoch}, step={train_steps + 1}: "
                            f"x_is_finite={x_is_finite}, target_is_finite={target_is_finite}"
                        )
                    note_skip(epoch, step_in_epoch)
                    continue

                local_oom = torch.tensor(0.0, device=accelerator.device)
                loss = None
                if use_diffusion:
                    timestep = torch.randint(0, diffusion.num_timesteps, (x.shape[0],), device=accelerator.device)
                rng_state = capture_rng_state()

                def compute_loss(x=x, target=target, timestep=timestep):
                    """The loss per sample of this batch (or the batch loss without diffusion)."""
                    if use_diffusion:
                        # Mirror your earlier logic: model(input=target, conditioned=x)
                        return diffusion.training_losses(
                            model, target, timestep, dict(conditioned=x),
                            **({"image_loss_fn": diffusion_loss_fn} if diffusion_loss_fn is not None else {}),
                        )["loss"]
                    return criterion(model(x, timestep=timestep), target)

                try:
                    with accelerator.autocast():
                        loss = compute_loss().mean()
                except Exception as error:
                    if not is_cuda_out_of_memory(error):
                        raise
                    local_oom.fill_(1.0)
                    if cuda_is_available():
                        torch.cuda.empty_cache()

                any_oom = accelerator.reduce(local_oom, reduction="sum").item() > 0
                if any_oom:
                    loss = None
                    clear_after_cuda_oom(opt)
                    if accelerator.is_main_process:
                        logger.warning(
                            f"Skipping CUDA out-of-memory training batch at epoch={epoch}, step={train_steps + 1}: "
                            f"x=({tensor_info_for_logging(x)}), target=({tensor_info_for_logging(target)})"
                        )
                    note_skip(epoch, step_in_epoch)
                    continue

                if not is_loss_finite(loss, accelerator):
                    loss_value = loss_value_for_logging(loss)
                    # Free this step's graph before anything else runs: keeping it would hold
                    # its activations in GPU memory and make every later batch run out of memory.
                    loss = None
                    opt.zero_grad(set_to_none=True)
                    if cuda_is_available():
                        torch.cuda.empty_cache()
                    if accelerator.is_main_process:
                        logger.warning(
                            f"Skipping non-finite training loss at epoch={epoch}, step={train_steps + 1}: "
                            f"loss={loss_value}"
                        )
                        if non_finite_dumps < max_non_finite_dumps:
                            non_finite_dumps += 1
                            dump_path = (
                                f"{results_dir}/{run_name}/checkpoints/non-finite-epoch{epoch:03d}-batch{step_in_epoch:07d}.pt"
                                if run_name else None
                            )
                            try:
                                report = diagnose_non_finite_loss(
                                    model,
                                    lambda autocast: (
                                        _autocast_context(accelerator, autocast, compute_loss)
                                    ),
                                    rng_state,
                                    {"x": x, "target": target, "timestep": timestep},
                                    dump_path=dump_path,
                                )
                                logger.warning("Non-finite loss diagnosis:\n" + "\n".join(report))
                            except Exception as error:  # the diagnosis must never stop training
                                logger.warning(f"Could not diagnose the non-finite loss: {error!r}")
                            finally:
                                if cuda_is_available():
                                    torch.cuda.empty_cache()
                    note_skip(epoch, step_in_epoch)
                    continue

                opt.zero_grad(set_to_none=True)
                accelerator.backward(loss)
                if max_grad_norm > 0:
                    grad_norm = accelerator.clip_grad_norm_(model.parameters(), max_grad_norm)
                    grad_norm = float(grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm)
                    if math.isfinite(grad_norm):
                        running_grad_norm += grad_norm
                        clipped_steps += int(grad_norm > max_grad_norm)
                opt.step()
                update_ema(ema, model)
                consecutive_skips = 0

                running_loss += loss.item()
                log_steps += 1
                train_steps += 1

                if resume and checkpoint_every and train_steps % checkpoint_every == 0:
                    save_last(epoch, step_in_epoch)

                # ---- logging ----
                if train_steps % log_every == 0:
                    torch.cuda.synchronize()
                    end_time = time()
                    steps_per_sec = log_steps / max(end_time - start_time, 1e-6)
                    avg_loss = running_loss / log_steps
                    avg_loss_tensor = torch.tensor(avg_loss, device=accelerator.device)
                    avg_loss_tensor = accelerator.reduce(avg_loss_tensor, reduction="mean")
                    avg_loss_val = avg_loss_tensor.item()

                    if accelerator.is_main_process:
                        logger.info(
                            f"(epoch={epoch:03d}, step={train_steps:07d}/{len_training_dataloader}, {train_steps/len_training_dataloader*100:.1f}%) "
                            f"train/loss={avg_loss_val:.4f}  speed={steps_per_sec:.2f} steps/s"
                            + (
                                f"  grad_norm={running_grad_norm / log_steps:.3g}  clipped={clipped_steps / log_steps:.0%}"
                                if max_grad_norm > 0 else ""
                            )
                        )
                        if wandb_logging and wandb is not None:
                            wandb.log(
                                {
                                    "train/loss": avg_loss_val,
                                    "train/steps_per_sec": steps_per_sec,
                                    **(
                                        {
                                            "train/grad_norm": running_grad_norm / log_steps,
                                            "train/clipped_fraction": clipped_steps / log_steps,
                                        }
                                        if max_grad_norm > 0 else {}
                                    ),
                                    "epoch": epoch,
                                    "global_step": train_steps,
                                },
                                step=train_steps,
                            )

                    running_loss = 0.0
                    running_grad_norm = 0.0
                    clipped_steps = 0
                    log_steps = 0
                    start_time = time()

            if status == "stopped":
                break

            # ---- validation (end of epoch) ----
            if validation_dataloader is not None:
                if resume:
                    # Validation can take hours: if it is interrupted, the next job repeats only it.
                    save_last(epoch, len_training_dataloader)
                val_loss = _run_validation_loop(
                    accelerator=accelerator,
                    model_for_eval=ema,               # evaluate EMA
                    diffusion=diffusion,
                    dataloader=validation_dataloader,
                    device=accelerator.device,
                    dtype=train_dtype,
                    use_diffusion=use_diffusion,
                    criterion=criterion,
                    extra_criteria=extra_val_criteria or None,
                    timestep_seed=0,  # deterministic validation timesteps
                    diffusion_loss_fn=diffusion_loss_fn,
                    **({"should_stop": lambda: bool(stop)} if resume else {}),
                )
                if val_loss is None:
                    status = "stopped"  # last.pt was saved just before validation
                    break
                val_loss_value, log_payload = build_val_log_payload(
                    val_loss,
                    use_diffusion=use_diffusion,
                    epoch=epoch,
                    train_steps=train_steps,
                )
                if accelerator.is_main_process:
                    logger.info(f"(epoch={epoch:03d}) val/loss={val_loss_value:.4f}")
                    for name, value in val_loss.items():
                        if name != "loss":
                            logger.info(f"(epoch={epoch:03d}) val/{name}={value:.4f}")
                    if wandb_logging and wandb is not None:
                        wandb.log(log_payload, step=train_steps)

                    # Save best
                    val_loss_is_finite = math.isfinite(val_loss_value)
                    is_best = val_loss_is_finite and val_loss_value < best_val_loss
                    save_missing_best = not best_checkpoint_saved
                    if is_best or save_missing_best:
                        if val_loss_is_finite:
                            best_val_loss = val_loss_value
                        best_checkpoint_saved = True
                        best_path = f"{checkpoint_dir}/best.pt"
                        ema.save(best_path)
                        if is_best:
                            logger.info(f"New best checkpoint (val_loss={val_loss_value:.4f}) saved to {best_path}")
                        else:
                            logger.warning(
                                "Validation loss is non-finite and no best checkpoint exists; "
                                f"saved fallback checkpoint to {best_path}"
                            )

                        if wandb_logging and wandb is not None and wandb_log_artifacts:
                            art = wandb.Artifact(f"{model_string_name}-best", type="model")
                            art.add_file(best_path)
                            wandb.log_artifact(art)

            if resume:
                save_last(epoch + 1, 0)
    finally:
        stop.restore()

    # ---- final checkpoint ----
    if accelerator.is_main_process:
        if status == "stopped":
            logger.info(
                f"Stopped by {stop.signal_name}; saved {last_path}. "
                "Run the same command again with resume to continue."
            )
        if wandb_logging and wandb is not None:
            wandb.summary["best/val_loss"] = best_val_loss
            wandb.finish()
    return status

import logging
import math
import importlib
from contextlib import contextmanager
from unittest.mock import Mock, patch

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import widitapp.training as training_module
from widitapp.training import (
    capture_rng_state,
    diagnose_non_finite_loss,
    _run_validation_loop,
    build_loss_fn,
    build_val_log_payload,
    clear_after_cuda_oom,
    create_logger,
    get_state_dict_for_saving,
    is_cuda_out_of_memory,
    is_loss_finite,
    is_finite_tensor,
    loss_value_for_logging,
    requires_grad,
    tensor_info_for_logging,
    update_ema,
)
from accelerate import Accelerator


class FakeAccelerator:
    def __init__(self, mixed_precision="no"):
        self.mixed_precision = mixed_precision
        self.device = torch.device("cpu")
        self.is_main_process = True

    def prepare(self, *args):
        return args if len(args) > 1 else args[0]

    def reduce(self, tensor, reduction="mean"):
        return tensor

    def backward(self, loss):
        loss.backward()

    def clip_grad_norm_(self, parameters, max_norm):
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm)

    def autocast(self):
        return torch.autocast(device_type="cpu", enabled=False)


class FakeWorkerAccelerator(FakeAccelerator):
    def __init__(self, mixed_precision="no"):
        super().__init__(mixed_precision=mixed_precision)
        self.is_main_process = False


class IdentityModel(torch.nn.Module):
    def forward(self, x, timestep=None, **kwargs):
        return x


@contextmanager
def mock_cuda_for_cpu_training():
    # Bypass the training CUDA requirement while keeping all computation on CPU.
    # Only widitapp's own check is faked: patching torch.cuda.is_available globally
    # makes torch internals (e.g. the optimizer's graph-capture health check) try to
    # initialise a real CUDA context, which fails on CUDA-built wheels without a GPU.
    with patch("widitapp.training.cuda_is_available", return_value=True), patch("torch.cuda.synchronize"):
        yield


def run_train_on_cpu(**kwargs):
    logger = logging.getLogger("train")
    old_handlers = list(logger.handlers)
    logger.handlers.clear()
    try:
        with patch("widitapp.training.Accelerator", FakeAccelerator), mock_cuda_for_cpu_training():
            return training_module.train(**kwargs)
    finally:
        logger.handlers.clear()
        logger.handlers.extend(old_handlers)


def test_create_logger_writes_file(tmp_path):
    logger = logging.getLogger("train")
    old_handlers = list(logger.handlers)
    logger.handlers.clear()
    try:
        log_dir = tmp_path
        train_logger = create_logger(str(log_dir))
        train_logger.info("hello")
        log_path = log_dir / "log.txt"
        assert log_path.exists()
        assert "hello" in log_path.read_text()
    finally:
        logger.handlers.clear()
        logger.handlers.extend(old_handlers)


def test_training_import_sets_wandb_to_none_when_import_fails():
    original_import = __import__

    def import_without_wandb(name, *args, **kwargs):
        if name == "wandb":
            raise RuntimeError("wandb import failed")
        return original_import(name, *args, **kwargs)

    try:
        with patch("builtins.__import__", side_effect=import_without_wandb):
            reloaded = importlib.reload(training_module)

        assert reloaded.wandb is None
    finally:
        importlib.reload(training_module)


def test_get_state_dict_for_saving_prefers_module():
    model = torch.nn.Linear(2, 2)

    class Wrapper:
        def __init__(self, module):
            self.module = module

    wrapped = Wrapper(model)
    state = get_state_dict_for_saving(wrapped)
    assert state.keys() == model.state_dict().keys()


def test_update_ema_applies_decay():
    model = torch.nn.Linear(2, 2, bias=False)
    ema = torch.nn.Linear(2, 2, bias=False)
    torch.nn.init.constant_(model.weight, 1.0)
    torch.nn.init.constant_(ema.weight, 0.0)

    update_ema(ema, model, decay=0.5)
    assert torch.allclose(ema.weight, torch.full_like(ema.weight, 0.5))


def test_update_ema_handles_module_prefix():
    model = torch.nn.Linear(2, 2, bias=False)
    ema = torch.nn.Linear(2, 2, bias=False)
    torch.nn.init.constant_(model.weight, 2.0)
    torch.nn.init.constant_(ema.weight, 0.0)

    class Wrapper(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

    update_ema(ema, Wrapper(model), decay=0.25)

    assert torch.allclose(ema.weight, torch.full_like(ema.weight, 1.5))


def test_requires_grad_toggles():
    model = torch.nn.Linear(2, 2)
    requires_grad(model, False)
    assert all(not p.requires_grad for p in model.parameters())
    requires_grad(model, True)
    assert all(p.requires_grad for p in model.parameters())


def test_run_validation_loop_supervised_zero_loss():
    x = torch.randn(4, 1, 8, 8)
    target = x.clone()
    ds = TensorDataset(x, target)
    dl = DataLoader(ds, batch_size=2)

    accelerator = Accelerator(mixed_precision="no")
    model = IdentityModel()

    loss = _run_validation_loop(
        accelerator=accelerator,
        model_for_eval=model,
        diffusion=None,
        dataloader=dl,
        device=accelerator.device,
        dtype=torch.float32,
        use_diffusion=False,
        criterion=build_loss_fn("mse"),
    )

    assert loss["loss"] == 0.0


def test_run_validation_loop_supervised_tracks_extra_criteria():
    x = torch.ones(4, 1)
    target = torch.zeros(4, 1)
    dl = DataLoader(TensorDataset(x, target), batch_size=2)
    accelerator = Accelerator(mixed_precision="no")
    model = IdentityModel()

    loss = _run_validation_loop(
        accelerator=accelerator,
        model_for_eval=model,
        diffusion=None,
        dataloader=dl,
        device=accelerator.device,
        dtype=torch.float32,
        use_diffusion=False,
        criterion=build_loss_fn("mse"),
        extra_criteria={
            "mse": torch.nn.MSELoss(reduction="mean"),
            "smoothl1": torch.nn.SmoothL1Loss(reduction="mean"),
        },
    )

    assert loss["loss"] == 1.0
    assert loss["mse"] == 1.0
    assert loss["smoothl1"] == 0.5


def test_run_validation_loop_empty_dataloader_returns_nan_loss():
    dl = DataLoader(TensorDataset(torch.empty(0, 1), torch.empty(0, 1)), batch_size=2)
    accelerator = Accelerator(mixed_precision="no")

    loss = _run_validation_loop(
        accelerator=accelerator,
        model_for_eval=IdentityModel(),
        diffusion=None,
        dataloader=dl,
        device=accelerator.device,
        dtype=torch.float32,
        use_diffusion=False,
        criterion=build_loss_fn("mse"),
    )

    assert math.isnan(loss["loss"])


def test_run_validation_loop_skips_non_finite_loss_batches():
    x = torch.tensor([[float("nan")], [1.0]])
    target = torch.zeros(2, 1)
    dl = DataLoader(TensorDataset(x, target), batch_size=1)
    accelerator = Accelerator(mixed_precision="no")

    loss = _run_validation_loop(
        accelerator=accelerator,
        model_for_eval=IdentityModel(),
        diffusion=None,
        dataloader=dl,
        device=accelerator.device,
        dtype=torch.float32,
        use_diffusion=False,
        criterion=build_loss_fn("mse"),
    )

    assert loss["loss"] == 1.0


def test_run_validation_loop_returns_nan_when_all_batches_are_non_finite():
    x = torch.full((2, 1), float("nan"))
    target = torch.zeros(2, 1)
    dl = DataLoader(TensorDataset(x, target), batch_size=1)
    accelerator = Accelerator(mixed_precision="no")

    loss = _run_validation_loop(
        accelerator=accelerator,
        model_for_eval=IdentityModel(),
        diffusion=None,
        dataloader=dl,
        device=accelerator.device,
        dtype=torch.float32,
        use_diffusion=False,
        criterion=build_loss_fn("mse"),
    )

    assert math.isnan(loss["loss"])


def test_run_validation_loop_diffusion_uses_mocked_diffusion():
    x = torch.randn(4, 1, 2, 2)
    target = torch.randn(4, 1, 2, 2)
    dl = DataLoader(TensorDataset(x, target), batch_size=2)
    accelerator = Accelerator(mixed_precision="no")

    class FakeDiffusion:
        num_timesteps = 10

        def __init__(self):
            self.training_losses = Mock(return_value={"mse": torch.tensor([0.25, 0.75])})

    diffusion = FakeDiffusion()

    loss = _run_validation_loop(
        accelerator=accelerator,
        model_for_eval=IdentityModel(),
        diffusion=diffusion,
        dataloader=dl,
        device=accelerator.device,
        dtype=torch.float32,
        use_diffusion=True,
        criterion=build_loss_fn("mse"),
    )

    assert loss["loss"] == 0.5
    assert diffusion.training_losses.call_count == 2


def test_run_validation_loop_rejects_bad_batch():
    class BadDataset(torch.utils.data.Dataset):
        def __len__(self):
            return 1

        def __getitem__(self, idx):
            return torch.randn(1, 8, 8)

    dl = DataLoader(BadDataset(), batch_size=1)
    accelerator = Accelerator(mixed_precision="no")
    model = IdentityModel()

    try:
        _run_validation_loop(
            accelerator=accelerator,
            model_for_eval=model,
            diffusion=None,
            dataloader=dl,
            device=accelerator.device,
            dtype=torch.float32,
            use_diffusion=False,
            criterion=build_loss_fn("mse"),
        )
        assert False, "Expected ValueError for invalid batch format"
    except ValueError:
        pass


def test_train_requires_cuda():
    with patch("widitapp.training.cuda_is_available", return_value=False):
        with pytest.raises(AssertionError, match="requires at least one GPU"):
            training_module.train(
                model=torch.nn.Linear(1, 1),
                training_dataloader=DataLoader(TensorDataset(torch.ones(1, 1), torch.zeros(1, 1))),
                use_diffusion=False,
            )


def test_train_uses_quiet_logger_for_non_main_process(tmp_path):
    class LinearWithTimestep(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 1, bias=False)

        def forward(self, x, timestep=None):
            return self.linear(x)

    dataloader = DataLoader(TensorDataset(torch.ones(1, 1), torch.zeros(1, 1)), batch_size=1)
    logger = logging.getLogger("train")
    old_handlers = list(logger.handlers)
    logger.handlers.clear()
    try:
        with patch("widitapp.training.Accelerator", FakeWorkerAccelerator), mock_cuda_for_cpu_training(), patch(
            "widitapp.training.create_logger"
        ) as create_logger:
            training_module.train(
                model=LinearWithTimestep(),
                training_dataloader=dataloader,
                results_dir=str(tmp_path),
                epochs=1,
                log_every=1,
                use_diffusion=False,
                precision="fp32",
                run_name="worker",
            )
    finally:
        logger.handlers.clear()
        logger.handlers.extend(old_handlers)

    create_logger.assert_not_called()
    assert not (tmp_path / "worker").exists()


def test_train_rejects_non_sequence_batch(tmp_path):
    class BadBatchDataset(torch.utils.data.Dataset):
        def __len__(self):
            return 1

        def __getitem__(self, index):
            return {"x": torch.ones(1), "target": torch.zeros(1)}

    class LinearWithTimestep(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 1)

        def forward(self, x, timestep=None):
            return self.linear(x)

    dataloader = DataLoader(BadBatchDataset(), batch_size=1)

    with pytest.raises(ValueError, match="Training dataloader must return"):
        run_train_on_cpu(
            model=LinearWithTimestep(),
            training_dataloader=dataloader,
            results_dir=str(tmp_path),
            epochs=1,
            use_diffusion=False,
            precision="fp32",
            run_name="bad-batch-type",
        )


def test_train_rejects_tuple_batch_with_invalid_length(tmp_path):
    class BadBatchDataset(torch.utils.data.Dataset):
        def __len__(self):
            return 1

        def __getitem__(self, index):
            return torch.ones(1), torch.zeros(1), torch.zeros(1), torch.zeros(1)

    class LinearWithTimestep(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 1)

        def forward(self, x, timestep=None):
            return self.linear(x)

    dataloader = DataLoader(BadBatchDataset(), batch_size=1)

    with pytest.raises(ValueError, match="Training dataloader must return"):
        run_train_on_cpu(
            model=LinearWithTimestep(),
            training_dataloader=dataloader,
            results_dir=str(tmp_path),
            epochs=1,
            use_diffusion=False,
            precision="fp32",
            run_name="bad-batch-length",
        )


def test_train_supervised_updates_model_and_writes_log(tmp_path):
    class LinearWithTimestep(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 1, bias=False)

        def forward(self, x, timestep=None):
            return self.linear(x)

    model = LinearWithTimestep()
    torch.nn.init.constant_(model.linear.weight, 1.0)
    initial_weight = model.linear.weight.detach().clone()
    dataloader = DataLoader(TensorDataset(torch.ones(2, 1), torch.zeros(2, 1)), batch_size=1)

    run_train_on_cpu(
        model=model,
        training_dataloader=dataloader,
        results_dir=str(tmp_path),
        epochs=1,
        log_every=1,
        use_diffusion=False,
        precision="fp32",
        learning_rate=0.1,
        run_name="unit-train",
    )

    assert not torch.allclose(model.linear.weight, initial_weight)
    log_text = (tmp_path / "unit-train" / "log.txt").read_text()
    assert "Training mode: supervised (no diffusion)" in log_text
    assert "train/loss=" in log_text


def test_train_logs_training_metrics_to_wandb(tmp_path):
    class LinearWithTimestep(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 1, bias=False)

        def forward(self, x, timestep=None):
            return self.linear(x)

    model = LinearWithTimestep()
    dataloader = DataLoader(TensorDataset(torch.ones(1, 1), torch.zeros(1, 1)), batch_size=1)
    fake_wandb = Mock()
    fake_wandb.summary = {}

    with patch("widitapp.training.wandb", fake_wandb):
        run_train_on_cpu(
            model=model,
            training_dataloader=dataloader,
            results_dir=str(tmp_path),
            epochs=1,
            log_every=1,
            use_diffusion=False,
            precision="fp32",
            learning_rate=0.01,
            run_name="wandb-train",
            wandb_logging=True,
            wandb_project="UnitProject",
            wandb_config={"custom": "value"},
        )

    fake_wandb.init.assert_called_once()
    _, init_kwargs = fake_wandb.init.call_args
    assert init_kwargs["project"] == "UnitProject"
    assert init_kwargs["name"] == "wandb-train"
    assert init_kwargs["dir"] == str(tmp_path / "wandb-train")
    assert init_kwargs["config"]["custom"] == "value"
    assert init_kwargs["config"]["use_diffusion"] is False
    assert init_kwargs["config"]["lr"] == 0.01
    fake_wandb.log.assert_called_once()
    log_payload, = fake_wandb.log.call_args.args
    assert "train/loss" in log_payload
    assert "train/steps_per_sec" in log_payload
    assert log_payload["epoch"] == 0
    assert log_payload["global_step"] == 1
    assert fake_wandb.log.call_args.kwargs["step"] == 1
    assert fake_wandb.summary["best/val_loss"] == float("inf")
    fake_wandb.finish.assert_called_once_with()


def test_train_warns_when_wandb_logging_requested_but_wandb_unavailable(tmp_path):
    class LinearWithTimestep(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 1, bias=False)

        def forward(self, x, timestep=None):
            return self.linear(x)

    dataloader = DataLoader(TensorDataset(torch.ones(1, 1), torch.zeros(1, 1)), batch_size=1)

    with patch("widitapp.training.wandb", None):
        run_train_on_cpu(
            model=LinearWithTimestep(),
            training_dataloader=dataloader,
            results_dir=str(tmp_path),
            epochs=1,
            log_every=100,
            use_diffusion=False,
            precision="fp32",
            run_name="wandb-missing",
            wandb_logging=True,
        )

    log_text = (tmp_path / "wandb-missing" / "log.txt").read_text()
    assert "wandb=True but package not available. Skipping W&B init." in log_text


def test_train_skips_non_finite_input_batch_before_forward(tmp_path):
    class CountingModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 1)
            self.forward_calls = 0

        def forward(self, x, timestep=None):
            self.forward_calls += 1
            return self.linear(x)

    model = CountingModel()
    x = torch.tensor([[float("nan")], [1.0]])
    target = torch.zeros(2, 1)
    dataloader = DataLoader(TensorDataset(x, target), batch_size=1, shuffle=False)

    run_train_on_cpu(
        model=model,
        training_dataloader=dataloader,
        results_dir=str(tmp_path),
        epochs=1,
        log_every=100,
        use_diffusion=False,
        precision="fp32",
        run_name="skip-nan",
    )

    assert model.forward_calls == 1
    log_text = (tmp_path / "skip-nan" / "log.txt").read_text()
    assert "Skipping non-finite training batch" in log_text
    assert "x_is_finite=False" in log_text


def test_train_skips_cuda_oom_forward_batch_and_continues(tmp_path):
    class OOMOnceModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 1)
            self.forward_calls = 0

        def forward(self, x, timestep=None):
            self.forward_calls += 1
            if self.forward_calls == 1:
                raise torch.OutOfMemoryError("CUDA out of memory")
            return self.linear(x)

    model = OOMOnceModel()
    dataloader = DataLoader(TensorDataset(torch.ones(2, 1), torch.zeros(2, 1)), batch_size=1)

    with patch("torch.cuda.empty_cache") as empty_cache:
        run_train_on_cpu(
            model=model,
            training_dataloader=dataloader,
            results_dir=str(tmp_path),
            epochs=1,
            log_every=100,
            use_diffusion=False,
            precision="fp32",
            run_name="skip-oom",
        )

    assert model.forward_calls == 2
    assert empty_cache.call_count == 2
    log_text = (tmp_path / "skip-oom" / "log.txt").read_text()
    assert "Skipping CUDA out-of-memory training batch" in log_text
    assert "shape=(1, 1)" in log_text


def test_train_reraises_non_cuda_oom_forward_error(tmp_path):
    class ErrorModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 1)

        def forward(self, x, timestep=None):
            raise RuntimeError("not a CUDA memory error")

    dataloader = DataLoader(TensorDataset(torch.ones(1, 1), torch.zeros(1, 1)), batch_size=1)

    with pytest.raises(RuntimeError, match="not a CUDA memory error"):
        run_train_on_cpu(
            model=ErrorModel(),
            training_dataloader=dataloader,
            results_dir=str(tmp_path),
            epochs=1,
            log_every=100,
            use_diffusion=False,
            precision="fp32",
            run_name="non-oom-error",
        )


def test_train_validation_saves_best_checkpoint(tmp_path):
    class SaveModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 1)

        def forward(self, x, timestep=None):
            return self.linear(x)

        def save(self, path):
            torch.save(self.state_dict(), path)

    model = SaveModel()
    training_dataloader = DataLoader(TensorDataset(torch.ones(1, 1), torch.zeros(1, 1)), batch_size=1)
    validation_dataloader = DataLoader(TensorDataset(torch.ones(1, 1), torch.zeros(1, 1)), batch_size=1)

    with patch("widitapp.training._run_validation_loop", return_value={"loss": 0.25}) as validation_loop:
        run_train_on_cpu(
            model=model,
            training_dataloader=training_dataloader,
            validation_dataloader=validation_dataloader,
            results_dir=str(tmp_path),
            epochs=1,
            log_every=100,
            use_diffusion=False,
            precision="fp32",
            run_name="validation",
        )

    validation_loop.assert_called_once()
    assert (tmp_path / "validation" / "checkpoints" / "best.pt").exists()
    log_text = (tmp_path / "validation" / "log.txt").read_text()
    assert "val/loss=0.2500" in log_text
    assert "New best checkpoint" in log_text


def test_train_validation_saves_fallback_checkpoint_when_val_loss_is_nan(tmp_path):
    class SaveModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 1)

        def forward(self, x, timestep=None):
            return self.linear(x)

        def save(self, path):
            torch.save(self.state_dict(), path)

    model = SaveModel()
    training_dataloader = DataLoader(TensorDataset(torch.ones(1, 1), torch.zeros(1, 1)), batch_size=1)
    validation_dataloader = DataLoader(TensorDataset(torch.ones(1, 1), torch.zeros(1, 1)), batch_size=1)

    with patch("widitapp.training._run_validation_loop", return_value={"loss": float("nan")}):
        run_train_on_cpu(
            model=model,
            training_dataloader=training_dataloader,
            validation_dataloader=validation_dataloader,
            results_dir=str(tmp_path),
            epochs=1,
            log_every=100,
            use_diffusion=False,
            precision="fp32",
            run_name="nan-validation",
        )

    assert (tmp_path / "nan-validation" / "checkpoints" / "best.pt").exists()
    log_text = (tmp_path / "nan-validation" / "log.txt").read_text()
    assert "val/loss=nan" in log_text
    assert "saved fallback checkpoint" in log_text


def test_train_logs_validation_and_best_artifact_to_wandb(tmp_path):
    class SaveModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 1)

        def forward(self, x, timestep=None):
            return self.linear(x)

        def save(self, path):
            torch.save(self.state_dict(), path)

    model = SaveModel()
    training_dataloader = DataLoader(TensorDataset(torch.ones(1, 1), torch.zeros(1, 1)), batch_size=1)
    validation_dataloader = DataLoader(TensorDataset(torch.ones(1, 1), torch.zeros(1, 1)), batch_size=1)
    fake_artifact = Mock()
    fake_wandb = Mock()
    fake_wandb.summary = {}
    fake_wandb.Artifact.return_value = fake_artifact

    with patch("widitapp.training.wandb", fake_wandb), patch(
        "widitapp.training._run_validation_loop",
        return_value={"loss": 0.25, "mse": 0.5, "smoothl1": 0.125, "custom": 0.75},
    ):
        run_train_on_cpu(
            model=model,
            training_dataloader=training_dataloader,
            validation_dataloader=validation_dataloader,
            results_dir=str(tmp_path),
            epochs=1,
            log_every=1,
            use_diffusion=False,
            precision="fp32",
            run_name="wandb-validation",
            wandb_logging=True,
            wandb_project="UnitProject",
            wandb_log_artifacts=True,
        )

    assert fake_wandb.log.call_count == 2
    train_payload = fake_wandb.log.call_args_list[0].args[0]
    val_payload = fake_wandb.log.call_args_list[1].args[0]
    assert "train/loss" in train_payload
    assert val_payload["val/loss"] == 0.25
    assert val_payload["val/mse"] == 0.5
    assert val_payload["val/smoothl1"] == 0.125
    assert val_payload["val/custom"] == 0.75
    fake_wandb.Artifact.assert_called_once_with("SaveModel-best", type="model")
    best_path = tmp_path / "wandb-validation" / "checkpoints" / "best.pt"
    fake_artifact.add_file.assert_called_once_with(str(best_path))
    fake_wandb.log_artifact.assert_called_once_with(fake_artifact)
    assert fake_wandb.summary["best/val_loss"] == 0.25
    fake_wandb.finish.assert_called_once_with()


@pytest.mark.parametrize("with_image_loss", [False, True])
def test_train_diffusion_uses_created_diffusion_and_updates_model(tmp_path, with_image_loss):
    image_loss = torch.nn.L1Loss() if with_image_loss else None
    class DiffusionModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, x, t, conditioned=None):
            return x * self.weight

    class FakeDiffusion:
        num_timesteps = 5

        def __init__(self):
            self.calls = []

        def training_losses(self, model, target, timestep, model_kwargs, **kwargs):
            assert kwargs == ({"image_loss_fn": image_loss} if with_image_loss else {})
            self.calls.append((target.detach().clone(), timestep.detach().clone(), model_kwargs))
            prediction = model(target, timestep, **model_kwargs)
            return {"loss": (prediction - 0.0).flatten(start_dim=1).mean(dim=1)}

    model = DiffusionModel()
    diffusion = FakeDiffusion()
    initial_weight = model.weight.detach().clone()
    dataloader = DataLoader(
        TensorDataset(torch.ones(2, 1, 1, 1), torch.ones(2, 1, 1, 1)),
        batch_size=1,
    )

    with patch("widitapp.training.create_diffusion", return_value=diffusion) as create_diffusion:
        run_train_on_cpu(
            model=model,
            training_dataloader=dataloader,
            results_dir=str(tmp_path),
            epochs=1,
            log_every=1,
            use_diffusion=True,
            precision="fp32",
            learning_rate=0.1,
            run_name="diffusion",
            diffusion_loss_fn=image_loss,
        )

    create_diffusion.assert_called_once_with(timestep_respacing="")
    assert len(diffusion.calls) == 2
    assert all(call[1].shape == (1,) for call in diffusion.calls)
    assert all("conditioned" in call[2] for call in diffusion.calls)
    assert not torch.allclose(model.weight, initial_weight)
    log_text = (tmp_path / "diffusion" / "log.txt").read_text()
    assert "Training mode: diffusion" in log_text
    assert "train/loss=" in log_text


def test_train_diffusion_skips_non_finite_loss_and_continues(tmp_path):
    class DiffusionModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, x, t, conditioned=None):
            return x * self.weight

    class FakeDiffusion:
        num_timesteps = 5

        def __init__(self):
            self.calls = 0

        def training_losses(self, model, target, timestep, model_kwargs):
            self.calls += 1
            if self.calls == 1:
                return {"loss": target.flatten(start_dim=1).mean(dim=1) * float("nan")}
            prediction = model(target, timestep, **model_kwargs)
            return {"loss": prediction.flatten(start_dim=1).mean(dim=1)}

    model = DiffusionModel()
    diffusion = FakeDiffusion()
    dataloader = DataLoader(
        TensorDataset(torch.ones(2, 1, 1, 1), torch.ones(2, 1, 1, 1)),
        batch_size=1,
    )

    with patch("widitapp.training.create_diffusion", return_value=diffusion):
        run_train_on_cpu(
            model=model,
            training_dataloader=dataloader,
            results_dir=str(tmp_path),
            epochs=1,
            log_every=100,
            use_diffusion=True,
            precision="fp32",
            learning_rate=0.1,
            run_name="diffusion-skip-loss",
        )

    # two training steps, and the first step replayed twice (mixed precision and fp32) to diagnose it
    assert diffusion.calls == 4
    log_text = (tmp_path / "diffusion-skip-loss" / "log.txt").read_text()
    assert "Skipping non-finite training loss" in log_text
    assert "Non-finite loss diagnosis" in log_text


def test_train_frees_the_graph_of_a_skipped_non_finite_step(tmp_path):
    """The graph of a non-finite step must not stay alive into the next step: on a GPU it holds the
    step's activations, so every later batch ran out of memory and training stopped learning."""
    import weakref

    class DiffusionModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, x, t, conditioned=None):
            return x * self.weight

    class FakeDiffusion:
        num_timesteps = 5

        def __init__(self):
            self.calls = 0
            self.nan_loss = None
            self.alive_at_next_step = None

        def training_losses(self, model, target, timestep, model_kwargs):
            self.calls += 1
            prediction = model(target, timestep, **model_kwargs)
            loss = prediction.flatten(start_dim=1).mean(dim=1)
            if self.calls == 1:
                loss = loss * float("nan")
                self.nan_loss = weakref.ref(loss)
                return {"loss": loss}
            if self.alive_at_next_step is None and self.calls == 4:  # the next training step
                self.alive_at_next_step = self.nan_loss() is not None
            return {"loss": loss}

    diffusion = FakeDiffusion()
    dataloader = DataLoader(TensorDataset(torch.ones(2, 1, 1, 1), torch.ones(2, 1, 1, 1)), batch_size=1)
    with patch("widitapp.training.create_diffusion", return_value=diffusion):
        run_train_on_cpu(
            model=DiffusionModel(), training_dataloader=dataloader, results_dir=str(tmp_path), epochs=1,
            log_every=100, use_diffusion=True, precision="fp32", learning_rate=0.1, run_name="free-graph",
        )
    assert diffusion.calls == 4
    assert diffusion.alive_at_next_step is False


@pytest.mark.parametrize("resume", [False, True])
def test_train_stops_after_too_many_consecutive_skips(tmp_path, resume):
    class DiffusionModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, x, t, conditioned=None):
            return x * self.weight

    class AlwaysNaN:
        num_timesteps = 5

        def training_losses(self, model, target, timestep, model_kwargs):
            return {"loss": model(target, timestep, **model_kwargs).flatten(start_dim=1).mean(dim=1) * float("nan")}

    dataloader = DataLoader(TensorDataset(torch.ones(6, 1, 1, 1), torch.ones(6, 1, 1, 1)), batch_size=1)
    with patch("widitapp.training.create_diffusion", return_value=AlwaysNaN()):
        with pytest.raises(RuntimeError, match="3 training batches in a row were skipped"):
            run_train_on_cpu(
                model=DiffusionModel(), training_dataloader=dataloader, results_dir=str(tmp_path), epochs=1,
                log_every=100, use_diffusion=True, precision="fp32", learning_rate=0.1, run_name="stop-skips",
                max_consecutive_skips=3, resume=resume,
            )
    assert (tmp_path / "stop-skips" / "checkpoints" / "last.pt").exists() == resume
    # only the first max_non_finite_dumps (3) non-finite batches are saved
    assert len(list((tmp_path / "stop-skips" / "checkpoints").glob("non-finite-*.pt"))) == 3


def test_train_resets_the_skip_count_after_a_good_step(tmp_path):
    class DiffusionModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, x, t, conditioned=None):
            return x * self.weight

    class EveryOtherNaN:
        num_timesteps = 5

        def __init__(self):
            self.steps = 0

        def training_losses(self, model, target, timestep, model_kwargs):
            loss = model(target, timestep, **model_kwargs).flatten(start_dim=1).mean(dim=1)
            return {"loss": loss * float("nan") if self.steps % 2 == 0 else loss}

    diffusion = EveryOtherNaN()
    dataloader = DataLoader(TensorDataset(torch.ones(6, 1, 1, 1), torch.ones(6, 1, 1, 1)), batch_size=1)

    def count_steps(*args, **kwargs):
        diffusion.steps += 1

    with patch("widitapp.training.create_diffusion", return_value=diffusion), \
            patch("widitapp.training.capture_rng_state", side_effect=lambda: count_steps() or {"cpu": torch.get_rng_state()}):
        run_train_on_cpu(
            model=DiffusionModel(), training_dataloader=dataloader, results_dir=str(tmp_path), epochs=1,
            log_every=100, use_diffusion=True, precision="fp32", learning_rate=0.1, run_name="reset-skips",
            max_consecutive_skips=2, max_non_finite_dumps=0,
        )


class Overflow(torch.nn.Module):
    """Gives infinity for large inputs, like an fp16 overflow."""

    def forward(self, x):
        return torch.where(x.abs() > 10, x * float("inf"), x)


class TraceModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.first = torch.nn.Linear(2, 2)
        self.overflow = Overflow()
        self.last = torch.nn.Linear(2, 1)
        with torch.no_grad():
            self.first.weight.fill_(100.0)
            self.first.bias.zero_()

    def forward(self, x):
        return self.last(self.overflow(self.first(x)))


def test_diagnose_non_finite_loss_finds_the_first_bad_module(tmp_path):
    model = TraceModel()
    x = torch.ones(3, 2)
    dump = tmp_path / "dump.pt"
    report = diagnose_non_finite_loss(
        model,
        lambda autocast: model(x).squeeze(1),
        capture_rng_state(),
        {"x": x},
        dump_path=str(dump),
    )
    text = "\n".join(report)
    assert "first non-finite output: overflow (Overflow)" in text
    assert "largest |activation|: first (Linear" in text
    assert "also non-finite in fp32" in text
    assert "non-finite parameters: 0" in text
    saved = torch.load(dump, weights_only=False)
    assert torch.equal(saved["inputs"]["x"], x)
    assert "first.weight" in saved["model"]
    assert saved["report"][0].startswith("  x:")


def test_diagnose_non_finite_loss_reports_a_mixed_precision_overflow():
    model = TraceModel()
    with torch.no_grad():
        model.first.weight.fill_(1.0)
    x = torch.ones(1, 2)

    def run_forward(autocast):
        out = model(x).squeeze(1)
        return out * float("inf") if autocast else out

    text = "\n".join(diagnose_non_finite_loss(model, run_forward, capture_rng_state(), {"x": x}))
    assert "no module output was non-finite" in text
    assert "finite in fp32: a mixed-precision overflow" in text


def test_diagnose_non_finite_loss_replays_the_same_noise():
    model = TraceModel()
    with torch.no_grad():
        model.first.weight.fill_(1.0)
    state = capture_rng_state()
    expected = torch.randn(4)
    seen = []

    def run_forward(autocast):
        noise = torch.randn(4)
        seen.append(noise)
        return model(noise[:2].unsqueeze(0)).squeeze(1)

    text = "\n".join(diagnose_non_finite_loss(model, run_forward, state, {}))
    assert "did not reproduce" in text
    assert "mixed-precision overflow" not in text
    assert len(seen) == 2
    assert all(torch.equal(noise, expected) for noise in seen)


def test_diagnose_non_finite_loss_lists_non_finite_parameters():
    model = TraceModel()
    with torch.no_grad():
        model.last.bias.fill_(float("nan"))
    x = torch.ones(1, 2) * 0.001
    text = "\n".join(diagnose_non_finite_loss(model, lambda autocast: model(x).squeeze(1), capture_rng_state(), {"x": x}))
    assert "non-finite parameters: 1 (first: last.bias)" in text
    assert "first non-finite output: last (Linear)" in text


@pytest.mark.parametrize("with_metrics", [False, True])
def test_train_diffusion_validation_passes_diffusion_to_validation_loop(tmp_path, with_metrics):
    metrics = {"custom": torch.nn.L1Loss()} if with_metrics else None
    class SaveModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, x, t, conditioned=None):
            return x * self.weight

        def save(self, path):
            torch.save(self.state_dict(), path)

    class FakeDiffusion:
        num_timesteps = 5

        def training_losses(self, model, target, timestep, model_kwargs):
            prediction = model(target, timestep, **model_kwargs)
            return {"loss": prediction.flatten(start_dim=1).mean(dim=1)}

    diffusion = FakeDiffusion()
    dataloader = DataLoader(
        TensorDataset(torch.ones(1, 1, 1, 1), torch.ones(1, 1, 1, 1)),
        batch_size=1,
    )
    validation_dataloader = DataLoader(
        TensorDataset(torch.ones(1, 1, 1, 1), torch.ones(1, 1, 1, 1)),
        batch_size=1,
    )

    with patch("widitapp.training.create_diffusion", return_value=diffusion), patch(
        "widitapp.training._run_validation_loop", return_value={"loss": 0.2}
    ) as validation_loop:
        run_train_on_cpu(
            model=SaveModel(),
            training_dataloader=dataloader,
            validation_dataloader=validation_dataloader,
            results_dir=str(tmp_path),
            epochs=1,
            log_every=100,
            use_diffusion=True,
            precision="fp32",
            run_name="diffusion-validation",
            metrics=metrics,
        )

    validation_loop.assert_called_once()
    _, kwargs = validation_loop.call_args
    assert kwargs["diffusion"] is diffusion
    assert kwargs["use_diffusion"] is True
    assert kwargs["extra_criteria"] is metrics
    assert (tmp_path / "diffusion-validation" / "checkpoints" / "best.pt").exists()


def test_build_loss_fn_returns_module_instance_unchanged():
    criterion = torch.nn.L1Loss()

    assert build_loss_fn(criterion) is criterion


@pytest.mark.parametrize(
    ("name", "expected_type"),
    [
        ("mse", torch.nn.MSELoss),
        ("l2", torch.nn.MSELoss),
        ("smoothl1", torch.nn.SmoothL1Loss),
        ("huber", torch.nn.SmoothL1Loss),
    ],
)
def test_build_loss_fn_accepts_known_names(name, expected_type):
    criterion = build_loss_fn(name)

    assert isinstance(criterion, expected_type)
    assert criterion.reduction == "mean"


def test_build_loss_fn_rejects_unknown_name():
    with pytest.raises(ValueError, match="Unknown loss_fn"):
        build_loss_fn("mae")


def test_build_val_log_payload_accepts_float():
    val_loss_value, payload = build_val_log_payload(
        1.25,
        use_diffusion=False,
        epoch=3,
        train_steps=10,
    )
    assert val_loss_value == 1.25
    assert payload["val/loss"] == 1.25
    assert payload["epoch"] == 3
    assert payload["global_step"] == 10
    assert "val/mse" not in payload
    assert "val/smoothl1" not in payload


def test_build_val_log_payload_accepts_dict():
    val_loss_value, payload = build_val_log_payload(
        {"loss": 0.5, "mse": 0.6, "smoothl1": 0.4},
        use_diffusion=False,
        epoch=1,
        train_steps=5,
    )
    assert val_loss_value == 0.5
    assert payload["val/loss"] == 0.5
    assert payload["val/mse"] == 0.6
    assert payload["val/smoothl1"] == 0.4


def test_build_val_log_payload_includes_requested_metrics_for_diffusion():
    val_loss_value, payload = build_val_log_payload(
        {"loss": 0.5, "mse": 0.6, "smoothl1": 0.4},
        use_diffusion=True,
        epoch=1,
        train_steps=5,
    )

    assert val_loss_value == 0.5
    assert payload == {
        "val/loss": 0.5, "val/mse": 0.6, "val/smoothl1": 0.4,
        "epoch": 1, "global_step": 5,
    }


def test_build_val_log_payload_uses_nan_for_missing_dict_loss():
    val_loss_value, payload = build_val_log_payload(
        {},
        use_diffusion=False,
        epoch=1,
        train_steps=5,
    )

    assert math.isnan(val_loss_value)
    assert math.isnan(payload["val/loss"])
    assert "val/mse" not in payload
    assert "val/smoothl1" not in payload


def test_is_loss_finite_accepts_finite_loss():
    accelerator = Accelerator(mixed_precision="no")

    assert is_loss_finite(
        torch.tensor(1.0, device=accelerator.device),
        accelerator,
    )


def test_is_loss_finite_rejects_nan_loss():
    accelerator = Accelerator(mixed_precision="no")

    assert not is_loss_finite(
        torch.tensor(float("nan"), device=accelerator.device),
        accelerator,
    )


def test_is_loss_finite_rejects_inf_loss():
    accelerator = Accelerator(mixed_precision="no")

    assert not is_loss_finite(
        torch.tensor(float("inf"), device=accelerator.device),
        accelerator,
    )


def test_loss_value_for_logging_returns_scalar_value():
    assert loss_value_for_logging(torch.tensor(1.25)) == 1.25


def test_loss_value_for_logging_returns_nan_for_non_scalar():
    assert math.isnan(loss_value_for_logging(torch.tensor([1.0, 2.0])))


def test_is_finite_tensor_accepts_finite_tensor():
    accelerator = Accelerator(mixed_precision="no")

    assert is_finite_tensor(
        torch.tensor([1.0, 2.0], device=accelerator.device),
        accelerator,
    )


def test_is_finite_tensor_rejects_nan_tensor():
    accelerator = Accelerator(mixed_precision="no")

    assert not is_finite_tensor(
        torch.tensor([1.0, float("nan")], device=accelerator.device),
        accelerator,
    )


def test_is_finite_tensor_rejects_inf_tensor():
    accelerator = Accelerator(mixed_precision="no")

    assert not is_finite_tensor(
        torch.tensor([1.0, float("inf")], device=accelerator.device),
        accelerator,
    )


def test_is_cuda_out_of_memory_accepts_torch_oom():
    out_of_memory_error = getattr(torch, "OutOfMemoryError", RuntimeError)

    assert is_cuda_out_of_memory(out_of_memory_error("CUDA out of memory"))


def test_is_cuda_out_of_memory_accepts_runtime_cuda_oom():
    assert is_cuda_out_of_memory(RuntimeError("CUDA out of memory. Tried to allocate 10 MiB."))


def test_is_cuda_out_of_memory_rejects_unrelated_runtime_error():
    assert not is_cuda_out_of_memory(RuntimeError("invalid tensor shape"))


def test_tensor_info_for_logging_includes_shape_dtype_and_device():
    tensor = torch.zeros(2, 3)

    info = tensor_info_for_logging(tensor)

    assert "shape=(2, 3)" in info
    assert "dtype=torch.float32" in info
    assert "device=cpu" in info


def test_clear_after_cuda_oom_clears_gradients_and_cuda_cache():
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)

    with patch("widitapp.training.cuda_is_available", return_value=True), patch(
        "torch.cuda.empty_cache"
    ) as empty_cache:
        clear_after_cuda_oom(optimizer)

    assert all(parameter.grad is None for parameter in model.parameters())
    empty_cache.assert_called_once_with()


def test_diffusion_validation_includes_custom_image_loss():
    accelerator = Accelerator(mixed_precision="no")
    criterion = torch.nn.L1Loss()
    diffusion = Mock(num_timesteps=10)
    diffusion.training_losses.return_value = {
        "mse": torch.tensor([1.0, 2.0]),
        "loss": torch.tensor([3.0, 5.0]),
    }
    data = torch.zeros(2, 1, 2, 2)
    result = _run_validation_loop(
        accelerator=accelerator, model_for_eval=IdentityModel(), diffusion=diffusion,
        dataloader=DataLoader(TensorDataset(data, data), batch_size=2),
        device=accelerator.device, dtype=torch.float32, use_diffusion=True,
        criterion=build_loss_fn("mse"), diffusion_loss_fn=criterion,
    )
    assert result["loss"] == 4.0
    assert diffusion.training_losses.call_args.kwargs["image_loss_fn"] is criterion


@pytest.mark.parametrize("use_diffusion", [False, True])
def test_validation_custom_metrics_do_not_change_loss(use_diffusion):
    from widitapp.diffusion import create_diffusion

    class CaptureMetric(torch.nn.Module):
        def forward(self, prediction, target):
            assert not torch.is_grad_enabled()
            assert not self.training
            self.prediction = prediction.clone()
            return (prediction - target).abs().mean()

    accelerator = Accelerator(mixed_precision="no")
    data = torch.ones(2, 1, 2, 2)
    model = IdentityModel()
    diffusion = create_diffusion("", learn_sigma=False) if use_diffusion else None
    kwargs = dict(
        accelerator=accelerator, model_for_eval=model, diffusion=diffusion,
        dataloader=DataLoader(TensorDataset(data, data), batch_size=2),
        device=accelerator.device, dtype=torch.float32,
        use_diffusion=use_diffusion, criterion=build_loss_fn("mse"),
    )
    baseline = _run_validation_loop(**kwargs)
    metric = CaptureMetric()
    result = _run_validation_loop(**kwargs, extra_criteria={"custom": metric})
    assert result["loss"] == baseline["loss"]
    expected_target = data.to(metric.prediction.device)
    assert result["custom"] == (metric.prediction - expected_target).abs().mean().item()
    if not use_diffusion:
        torch.testing.assert_close(metric.prediction, expected_target)
    _, payload = build_val_log_payload(result, use_diffusion=use_diffusion, epoch=1, train_steps=2)
    assert payload["val/custom"] == result["custom"]


def test_nonfinite_metric_does_not_discard_finite_validation_loss():
    class NanMetric(torch.nn.Module):
        def forward(self, prediction, target):
            return prediction.mean() * float("nan")

    accelerator = Accelerator(mixed_precision="no")
    data = torch.ones(2, 1, 2, 2)
    result = _run_validation_loop(
        accelerator=accelerator, model_for_eval=IdentityModel(), diffusion=None,
        dataloader=DataLoader(TensorDataset(data, data), batch_size=2),
        device=accelerator.device, dtype=torch.float32, use_diffusion=False,
        criterion=build_loss_fn("mse"), extra_criteria={"custom": NanMetric()},
    )
    assert result["loss"] == 0.0
    assert math.isnan(result["custom"])


@pytest.mark.parametrize("name", ["", "loss", "val/custom", 1])
def test_validation_rejects_invalid_metric_names(name):
    accelerator = FakeAccelerator()
    model = Mock(spec=torch.nn.Module)
    data = torch.ones(2, 1, 2, 2)
    with pytest.raises(ValueError, match="Metric names must be nonempty, omit 'val/', and cannot be 'loss'"):
        _run_validation_loop(
            accelerator=accelerator, model_for_eval=model, diffusion=None,
            dataloader=DataLoader(TensorDataset(data, data), batch_size=2),
            device=accelerator.device, dtype=torch.float32, use_diffusion=False,
            criterion=build_loss_fn("mse"), extra_criteria={name: torch.nn.L1Loss()},
        )
    model.assert_not_called()


@pytest.mark.parametrize("output_kind", ["python_scalar", "per_example", "unreduced"])
def test_validation_rejects_metrics_without_scalar_tensor_output(output_kind):
    class InvalidMetric(torch.nn.Module):
        def forward(self, prediction, target):
            errors = (prediction - target).abs()
            if output_kind == "python_scalar":
                return errors.mean().item()
            if output_kind == "per_example":
                return errors.flatten(start_dim=1).mean(dim=1)
            return errors

    accelerator = FakeAccelerator()
    data = torch.ones(2, 1, 2, 2)
    with pytest.raises(ValueError, match="Metric 'custom' must return a scalar batch mean tensor"):
        _run_validation_loop(
            accelerator=accelerator, model_for_eval=IdentityModel(), diffusion=None,
            dataloader=DataLoader(TensorDataset(data, data), batch_size=2),
            device=accelerator.device, dtype=torch.float32, use_diffusion=False,
            criterion=build_loss_fn("mse"), extra_criteria={"custom": InvalidMetric()},
        )


class ScaleModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, x, timestep=None, **kwargs):
        return x * self.weight


def _train_one_step_with_large_gradient(tmp_path, max_grad_norm, run_name):
    model = ScaleModel()
    # target far from the prediction: the gradient of the MSE loss is about 2 * 1000 = 2000
    dataloader = DataLoader(TensorDataset(torch.ones(1, 1, 1, 1), torch.full((1, 1, 1, 1), 1001.0)), batch_size=1)
    run_train_on_cpu(
        model=model, training_dataloader=dataloader, results_dir=str(tmp_path), epochs=1, log_every=1,
        use_diffusion=False, precision="fp32", learning_rate=0.1, run_name=run_name, max_grad_norm=max_grad_norm,
    )
    return model.weight.item(), (tmp_path / run_name / "log.txt").read_text()


def test_train_clips_gradients(tmp_path):
    unclipped, unclipped_log = _train_one_step_with_large_gradient(tmp_path, 0.0, "no-clip")
    clipped, clipped_log = _train_one_step_with_large_gradient(tmp_path, 1.0, "clip")
    # Adam's first step moves a weight by about the learning rate whatever the gradient's size,
    # so check the direction here and the clipped norm in test_train_clipping_bounds_the_gradient
    assert unclipped > 1.0 and clipped > 1.0
    assert "grad_norm=" not in unclipped_log
    assert "grad_norm=2e+03" in clipped_log
    assert "clipped=100%" in clipped_log


def test_train_clipping_bounds_the_gradient(tmp_path):
    seen = []
    original = torch.nn.utils.clip_grad_norm_

    def spy(parameters, max_norm):
        parameters = list(parameters)
        norm = original(parameters, max_norm)
        seen.append(torch.sqrt(sum(p.grad.pow(2).sum() for p in parameters)).item())
        return norm

    with patch("torch.nn.utils.clip_grad_norm_", side_effect=spy):
        _train_one_step_with_large_gradient(tmp_path, 1.0, "clip-bound")
    assert seen and seen[0] == pytest.approx(1.0, rel=1e-4)


def test_train_rejects_negative_max_grad_norm(tmp_path):
    with pytest.raises(ValueError, match="max_grad_norm"):
        _train_one_step_with_large_gradient(tmp_path, -1.0, "bad")

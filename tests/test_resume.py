"""Tests for resuming training from checkpoints/last.pt."""
import logging
import os
import signal
from copy import deepcopy
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import widitapp.training as training_module
from widitapp.apps import WiDiTApp
from widitapp.training import (
    LAST_CHECKPOINT_NAME,
    StopRequest,
    load_resume_checkpoint,
    save_resume_checkpoint,
)

from .test_training import FakeAccelerator, mock_cuda_for_cpu_training, run_train_on_cpu


class Linear(torch.nn.Module):
    def __init__(self, signal_on_call: int | None = None):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)
        self.calls = 0
        self.signal_on_call = signal_on_call

    def forward(self, x, timestep=None):
        self.calls += 1
        if self.signal_on_call is not None and self.calls == self.signal_on_call:
            os.kill(os.getpid(), signal.SIGUSR1)
        return self.linear(x)

    def save(self, path):
        torch.save(self.state_dict(), path)


def make_model(seed=0, **kwargs):
    torch.manual_seed(seed)
    return Linear(**kwargs)


def make_dataloader(batches=4):
    # Identical samples, so an epoch continued with a new order sees the same data.
    return DataLoader(TensorDataset(torch.ones(batches, 1), torch.full((batches, 1), 3.0)), batch_size=1)


def train_kwargs(tmp_path, **kwargs):
    defaults = dict(
        results_dir=str(tmp_path),
        log_every=1000,
        use_diffusion=False,
        precision="fp32",
        learning_rate=0.05,
        run_name="run",
    )
    defaults.update(kwargs)
    return defaults


def last_path(tmp_path, run_name="run"):
    return tmp_path / run_name / "checkpoints" / LAST_CHECKPOINT_NAME


def weights(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def assert_same_weights(a, b):
    assert a.keys() == b.keys()
    for key in a:
        assert torch.allclose(a[key], b[key]), key


def test_resume_needs_run_name(tmp_path):
    with pytest.raises(ValueError, match="run_name"):
        run_train_on_cpu(model=make_model(), training_dataloader=make_dataloader(), epochs=1, resume=True,
                         **train_kwargs(tmp_path, run_name=None))


def test_checkpoint_every_must_not_be_negative(tmp_path):
    with pytest.raises(ValueError, match="checkpoint_every"):
        run_train_on_cpu(model=make_model(), training_dataloader=make_dataloader(), epochs=1, resume=True,
                         checkpoint_every=-1, **train_kwargs(tmp_path))


def test_save_and_load_resume_checkpoint_round_trip(tmp_path):
    model, ema = make_model(1), make_model(2)
    opt = torch.optim.AdamW(model.parameters(), lr=0.1)
    model(torch.ones(1, 1)).sum().backward()
    opt.step()
    scaler = Mock()
    scaler.state_dict.return_value = {"scale": 1024.0}
    path = str(tmp_path / "last.pt")

    save_resume_checkpoint(
        path, model=model, ema=ema, optimizer=opt, scaler=scaler, epoch=3, step_in_epoch=7,
        train_steps=99, best_val_loss=0.5, best_checkpoint_saved=True, wandb_run_id="abc",
    )
    state = load_resume_checkpoint(path)

    assert not os.path.exists(path + ".tmp")
    assert (state["epoch"], state["step_in_epoch"], state["train_steps"]) == (3, 7, 99)
    assert state["best_val_loss"] == 0.5 and state["best_checkpoint_saved"] is True
    assert state["wandb_run_id"] == "abc"
    assert state["scaler"] == {"scale": 1024.0}
    assert_same_weights(state["model"], model.state_dict())
    assert_same_weights(state["ema"], ema.state_dict())
    assert state["optimizer"]["state"]  # AdamW moments were saved


def test_load_resume_checkpoint_rejects_weights_only_file(tmp_path):
    path = tmp_path / "best.pt"
    torch.save(make_model().state_dict(), path)
    with pytest.raises(ValueError, match="not a resume checkpoint"):
        load_resume_checkpoint(str(path))


def test_without_resume_no_last_checkpoint_is_written(tmp_path):
    run_train_on_cpu(model=make_model(), training_dataloader=make_dataloader(), epochs=1, **train_kwargs(tmp_path))
    assert not last_path(tmp_path).exists()


def test_resume_writes_last_checkpoint_at_epoch_end(tmp_path):
    status = run_train_on_cpu(model=make_model(), training_dataloader=make_dataloader(4), epochs=2, resume=True,
                              **train_kwargs(tmp_path))
    state = load_resume_checkpoint(str(last_path(tmp_path)))
    assert status == "completed"
    assert (state["epoch"], state["step_in_epoch"], state["train_steps"]) == (2, 0, 8)


def test_training_in_two_jobs_matches_training_in_one(tmp_path):
    straight = make_model()
    run_train_on_cpu(model=straight, training_dataloader=make_dataloader(), epochs=3,
                     **train_kwargs(tmp_path, run_name="straight"))

    first = make_model()
    run_train_on_cpu(model=first, training_dataloader=make_dataloader(), epochs=1, resume=True,
                     **train_kwargs(tmp_path, run_name="split"))
    second = make_model(seed=123)  # different initial weights: they must all come from last.pt
    status = run_train_on_cpu(model=second, training_dataloader=make_dataloader(), epochs=3, resume=True,
                              **train_kwargs(tmp_path, run_name="split"))

    assert status == "completed"
    assert_same_weights(weights(second), weights(straight))
    assert load_resume_checkpoint(str(last_path(tmp_path, "split")))["train_steps"] == 12
    log_text = (tmp_path / "split" / "log.txt").read_text()
    assert "Resuming from" in log_text and "epoch=1, step_in_epoch=0, global_step=4" in log_text


def test_signal_stops_mid_epoch_and_resume_finishes_the_epoch(tmp_path):
    straight = make_model()
    run_train_on_cpu(model=straight, training_dataloader=make_dataloader(5), epochs=2,
                     **train_kwargs(tmp_path, run_name="straight"))

    interrupted = make_model(signal_on_call=3)
    previous_handler = signal.getsignal(signal.SIGUSR1)
    status = run_train_on_cpu(model=interrupted, training_dataloader=make_dataloader(5), epochs=2, resume=True,
                              **train_kwargs(tmp_path))
    state = load_resume_checkpoint(str(last_path(tmp_path)))

    assert status == "stopped"
    assert (state["epoch"], state["step_in_epoch"], state["train_steps"]) == (0, 3, 3)
    assert signal.getsignal(signal.SIGUSR1) is previous_handler
    log_text = (tmp_path / "run" / "log.txt").read_text()
    assert "Stopped by SIGUSR1" in log_text

    resumed = make_model(seed=7)
    status = run_train_on_cpu(model=resumed, training_dataloader=make_dataloader(5), epochs=2, resume=True,
                              **train_kwargs(tmp_path))

    assert status == "completed"
    assert resumed.calls == 2 + 5  # the 2 batches left in epoch 0, then all of epoch 1
    assert load_resume_checkpoint(str(last_path(tmp_path)))["train_steps"] == 10
    assert_same_weights(weights(resumed), weights(straight))
    assert "Continuing epoch 0 with its last 2 batches" in (tmp_path / "run" / "log.txt").read_text()


def test_stop_skips_validation_of_the_unfinished_epoch(tmp_path):
    validation = make_dataloader(1)
    with patch("widitapp.training._run_validation_loop", return_value={"loss": 0.5}) as loop:
        status = run_train_on_cpu(model=make_model(signal_on_call=2), training_dataloader=make_dataloader(4),
                                  validation_dataloader=validation, epochs=1, resume=True, **train_kwargs(tmp_path))
    assert status == "stopped"
    loop.assert_not_called()


def test_checkpoint_every_saves_during_the_epoch(tmp_path):
    with patch("widitapp.training.save_resume_checkpoint", wraps=save_resume_checkpoint) as save:
        run_train_on_cpu(model=make_model(), training_dataloader=make_dataloader(5), epochs=1, resume=True,
                         checkpoint_every=2, **train_kwargs(tmp_path))
    positions = [(c.kwargs["epoch"], c.kwargs["step_in_epoch"], c.kwargs["train_steps"]) for c in save.call_args_list]
    assert positions == [(0, 2, 2), (0, 4, 4), (1, 0, 5)]


def test_resume_after_all_epochs_does_nothing(tmp_path):
    run_train_on_cpu(model=make_model(), training_dataloader=make_dataloader(), epochs=2, resume=True,
                     **train_kwargs(tmp_path))
    finished = load_resume_checkpoint(str(last_path(tmp_path)))

    again = make_model(seed=5)
    status = run_train_on_cpu(model=again, training_dataloader=make_dataloader(), epochs=2, resume=True,
                              **train_kwargs(tmp_path))

    assert status == "completed"
    assert again.calls == 0
    assert_same_weights(weights(again), finished["model"])
    assert "nothing to do" in (tmp_path / "run" / "log.txt").read_text()


def test_more_epochs_can_be_added_on_resume(tmp_path):
    run_train_on_cpu(model=make_model(), training_dataloader=make_dataloader(3), epochs=1, resume=True,
                     **train_kwargs(tmp_path))
    more = make_model()
    run_train_on_cpu(model=more, training_dataloader=make_dataloader(3), epochs=2, resume=True,
                     **train_kwargs(tmp_path))
    assert more.calls == 3
    assert load_resume_checkpoint(str(last_path(tmp_path)))["epoch"] == 2


def test_resume_keeps_best_validation_loss(tmp_path):
    with patch("widitapp.training._run_validation_loop", return_value={"loss": 0.1}):
        run_train_on_cpu(model=make_model(), training_dataloader=make_dataloader(2),
                         validation_dataloader=make_dataloader(1), epochs=1, resume=True, **train_kwargs(tmp_path))
    best = tmp_path / "run" / "checkpoints" / "best.pt"
    best_weights = torch.load(best)

    with patch("widitapp.training._run_validation_loop", return_value={"loss": 0.2}):
        run_train_on_cpu(model=make_model(), training_dataloader=make_dataloader(2),
                         validation_dataloader=make_dataloader(1), epochs=2, resume=True, **train_kwargs(tmp_path))

    assert_same_weights(torch.load(best), best_weights)  # the worse epoch did not replace best.pt
    assert load_resume_checkpoint(str(last_path(tmp_path)))["best_val_loss"] == 0.1


def test_resume_restores_optimizer_and_ema_states(tmp_path):
    run_train_on_cpu(model=make_model(), training_dataloader=make_dataloader(), epochs=1, resume=True,
                     **train_kwargs(tmp_path))
    saved = load_resume_checkpoint(str(last_path(tmp_path)))

    captured = {}
    real_load = torch.optim.AdamW.load_state_dict

    def capture(self, state_dict):
        captured["optimizer"] = state_dict
        return real_load(self, state_dict)

    model = make_model(seed=9)
    with patch.object(torch.optim.AdamW, "load_state_dict", capture), \
            patch("widitapp.training.deepcopy", side_effect=lambda m: captured.setdefault("ema", deepcopy(m))):
        run_train_on_cpu(model=model, training_dataloader=make_dataloader(), epochs=1, resume=True,
                         **train_kwargs(tmp_path))

    assert captured["optimizer"]["state"].keys() == saved["optimizer"]["state"].keys()
    assert_same_weights(weights(captured["ema"]), saved["ema"])


class ScalerAccelerator(FakeAccelerator):
    scaler = None

    def __init__(self, mixed_precision="no"):
        super().__init__(mixed_precision)
        self.scaler = ScalerAccelerator.scaler


def test_resume_saves_and_restores_gradient_scaler(tmp_path):
    scaler = Mock()
    scaler.state_dict.return_value = {"scale": 2048.0}
    ScalerAccelerator.scaler = scaler
    # run_train_on_cpu patches in FakeAccelerator, so patch the accelerator here instead
    logger = logging.getLogger("train")
    old_handlers = list(logger.handlers)
    logger.handlers.clear()
    with patch("widitapp.training.Accelerator", ScalerAccelerator), mock_cuda_for_cpu_training():
        training_module.train(model=make_model(), training_dataloader=make_dataloader(), epochs=1, resume=True,
                              **train_kwargs(tmp_path))
        assert load_resume_checkpoint(str(last_path(tmp_path)))["scaler"] == {"scale": 2048.0}

        scaler.reset_mock()
        training_module.train(model=make_model(), training_dataloader=make_dataloader(), epochs=2, resume=True,
                              **train_kwargs(tmp_path))
    logger.handlers.clear()
    logger.handlers.extend(old_handlers)
    scaler.load_state_dict.assert_called_once_with({"scale": 2048.0})


def test_resume_continues_the_same_wandb_run(tmp_path):
    fake_wandb = MagicMock()
    fake_wandb.run.id = "run-id-1"
    with patch.object(training_module, "wandb", fake_wandb):
        run_train_on_cpu(model=make_model(), training_dataloader=make_dataloader(), epochs=1, resume=True,
                         wandb_logging=True, **train_kwargs(tmp_path))
        assert "id" not in fake_wandb.init.call_args.kwargs
        run_train_on_cpu(model=make_model(), training_dataloader=make_dataloader(), epochs=2, resume=True,
                         wandb_logging=True, **train_kwargs(tmp_path))
    assert fake_wandb.init.call_args.kwargs["id"] == "run-id-1"
    assert fake_wandb.init.call_args.kwargs["resume"] == "allow"


def test_stop_request_records_signal_and_restores_handlers():
    previous = signal.getsignal(signal.SIGTERM)
    stop = StopRequest().install()
    try:
        assert not stop
        os.kill(os.getpid(), signal.SIGTERM)
        assert stop and stop.signal_name == "SIGTERM"
    finally:
        stop.restore()
    assert signal.getsignal(signal.SIGTERM) is previous


def test_app_train_passes_resume_options(tmp_path):
    app = WiDiTApp()
    app.model = Mock(return_value=torch.nn.Linear(1, 1))
    app.dataloaders = Mock(return_value=(object(), None))
    with patch("widitapp.training.train") as train:
        app.train(results_dir=tmp_path, use_diffusion=False, run_name="r", resume=True, checkpoint_every=500)
    assert train.call_args.kwargs["resume"] is True
    assert train.call_args.kwargs["checkpoint_every"] == 500


def test_last_checkpoint_is_saved_just_before_validation(tmp_path):
    seen = {}

    def validation(**kwargs):
        seen["state"] = load_resume_checkpoint(str(last_path(tmp_path)))
        return {"loss": 0.5}

    with patch("widitapp.training._run_validation_loop", side_effect=validation):
        run_train_on_cpu(model=make_model(), training_dataloader=make_dataloader(3),
                         validation_dataloader=make_dataloader(1), epochs=1, resume=True, **train_kwargs(tmp_path))

    assert (seen["state"]["epoch"], seen["state"]["step_in_epoch"], seen["state"]["train_steps"]) == (0, 3, 3)


class CountingLinear(Linear):
    """Counts training and validation calls across the model and its EMA copy (class attribute,
    so deepcopy shares it), and can send SIGUSR1 on a given validation call."""

    counts = {"train": 0, "eval": 0}
    signal_on_eval_call = None

    def forward(self, x, timestep=None):
        mode = "train" if self.training else "eval"
        CountingLinear.counts[mode] += 1
        if mode == "eval" and CountingLinear.counts["eval"] == CountingLinear.signal_on_eval_call:
            os.kill(os.getpid(), signal.SIGUSR1)
        return self.linear(x)


def make_counting_model(seed=0, signal_on_eval_call=None):
    CountingLinear.counts = {"train": 0, "eval": 0}
    CountingLinear.signal_on_eval_call = signal_on_eval_call
    torch.manual_seed(seed)
    return CountingLinear()


def test_signal_during_validation_stops_and_resume_repeats_only_validation(tmp_path):
    # The signal arrives during the first of 3 validation batches.
    status = run_train_on_cpu(model=make_counting_model(signal_on_eval_call=1), training_dataloader=make_dataloader(3),
                              validation_dataloader=make_dataloader(3), epochs=1, resume=True,
                              **train_kwargs(tmp_path))
    state = load_resume_checkpoint(str(last_path(tmp_path)))
    log_text = (tmp_path / "run" / "log.txt").read_text()

    assert status == "stopped"
    assert CountingLinear.counts == {"train": 3, "eval": 1}  # validation stopped after its first batch
    assert (state["epoch"], state["step_in_epoch"], state["train_steps"]) == (0, 3, 3)
    assert "val/loss" not in log_text
    assert not (tmp_path / "run" / "checkpoints" / "best.pt").exists()

    status = run_train_on_cpu(model=make_counting_model(seed=11), training_dataloader=make_dataloader(3),
                              validation_dataloader=make_dataloader(3), epochs=1, resume=True,
                              **train_kwargs(tmp_path))
    state = load_resume_checkpoint(str(last_path(tmp_path)))
    log_text = (tmp_path / "run" / "log.txt").read_text()

    assert status == "completed"
    assert CountingLinear.counts == {"train": 0, "eval": 3}  # only validation ran again, in full
    assert (state["epoch"], state["step_in_epoch"], state["train_steps"]) == (1, 0, 3)
    assert "Training for epoch 0 had finished; continuing with its validation" in log_text
    assert "val/loss=" in log_text
    assert (tmp_path / "run" / "checkpoints" / "best.pt").exists()


def test_validation_loop_returns_none_when_asked_to_stop():
    dataloader = DataLoader(TensorDataset(torch.ones(2, 1), torch.ones(2, 1)), batch_size=1)
    result = training_module._run_validation_loop(
        accelerator=FakeAccelerator(), model_for_eval=torch.nn.Identity(), diffusion=None, dataloader=dataloader,
        device=torch.device("cpu"), dtype=torch.float32, use_diffusion=False, criterion=torch.nn.MSELoss(),
        should_stop=lambda: True,
    )
    assert result is None


def test_validation_is_not_stoppable_without_resume(tmp_path):
    with patch("widitapp.training._run_validation_loop", return_value={"loss": 0.5}) as loop:
        run_train_on_cpu(model=make_model(), training_dataloader=make_dataloader(2),
                         validation_dataloader=make_dataloader(1), epochs=1, **train_kwargs(tmp_path))
    assert "should_stop" not in loop.call_args.kwargs
    assert not last_path(tmp_path).exists()


class RebuildingLinear(torch.nn.Module):
    """Like WiDiT's output head: loading a state dict saved without the optional `extra` module
    rebuilds the model to match (new module objects, `extra` removed)."""

    def __init__(self, extra: bool = True):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)
        self.extra = torch.nn.Linear(1, 1) if extra else None

    def forward(self, x, timestep=None):
        out = self.linear(x)
        return out + self.extra(x) if self.extra is not None else out

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if self.extra is not None and prefix + "extra.weight" not in state_dict:
            self.linear = torch.nn.Linear(1, 1)
            self.extra = None
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def save(self, path):
        torch.save(self.state_dict(), path)


def test_resume_into_model_that_is_rebuilt_on_loading(tmp_path):
    """A run resumed with a model built differently from the checkpoint (as a WiDiT built with a
    newer default head, whose head is rebuilt to match the checkpoint when loaded) keeps training
    the rebuilt modules: the weights are loaded before the EMA copy and the optimizer are made."""
    torch.manual_seed(0)
    run_train_on_cpu(model=RebuildingLinear(extra=False), training_dataloader=make_dataloader(),
                     epochs=1, resume=True, **train_kwargs(tmp_path))
    after_first = load_resume_checkpoint(str(last_path(tmp_path)))
    assert "extra.weight" not in after_first["model"]

    model = RebuildingLinear(extra=True)
    run_train_on_cpu(model=model, training_dataloader=make_dataloader(), epochs=2, resume=True,
                     **train_kwargs(tmp_path))
    assert model.extra is None
    after_second = load_resume_checkpoint(str(last_path(tmp_path)))
    assert set(after_second["model"]) == set(after_first["model"])
    assert set(after_second["ema"]) == set(after_first["model"])
    # The second job trained the rebuilt layer (it was in the optimizer), and the EMA followed it.
    assert not torch.allclose(after_second["model"]["linear.weight"], after_first["model"]["linear.weight"])
    assert not torch.allclose(after_second["ema"]["linear.weight"], after_first["ema"]["linear.weight"])
    torch.testing.assert_close(model.linear.weight.detach(), after_second["model"]["linear.weight"])

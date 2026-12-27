from unittest.mock import ANY, Mock, patch

import pytest
import torch
from torch.utils.data import TensorDataset

from widitapp import WiDiTApp


def test_app_model_builds():
    app = WiDiTApp()

    model = app.model(
        dim=2,
        in_channels=1,
        use_diffusion=False,
        hidden_size=64,
        depth=1,
        num_heads=4,
        patch_size=2,
        window_size=4,
        mlp_ratio=2.0,
        use_flash_attention=False,
    )

    assert isinstance(model, torch.nn.Module)
    assert hasattr(model, "config")


def test_app_model_builds_unet():
    from widit import Unet

    app = WiDiTApp()
    model = app.model(
        unet=True,
        dim=2,
        in_channels=1,
        use_diffusion=False,
        filters=32,
        kernel_size=3,
        layers=2,
    )

    assert isinstance(model, Unet)
    assert model.spatial_dim == 2


def test_app_model_loads_checkpoint_when_provided(tmp_path):
    app = WiDiTApp()
    checkpoint = tmp_path / "model.pt"
    loaded_model = object()

    with patch("widit.load_model", return_value=loaded_model) as load_model:
        model = app.model(checkpoint=checkpoint)

    assert model is loaded_model
    load_model.assert_called_once_with(checkpoint)


@pytest.mark.parametrize("dim_alias", ["spatial_dim", "spatial_dims"])
def test_app_model_accepts_spatial_dimension_aliases(dim_alias):
    app = WiDiTApp()
    built_model = torch.nn.Linear(1, 1)

    with patch("widit.WiDiT", return_value=built_model) as widit:
        model = WiDiTApp.model.func(
            app,
            use_diffusion=True,
            in_channels=2,
            hidden_size=32,
            depth=2,
            num_heads=4,
            patch_size=2,
            window_size=3,
            mlp_ratio=2.5,
            use_flash_attention=False,
            timestep_embed_dim=16,
            **{dim_alias: 3},
        )

    assert model is built_model
    widit.assert_called_once_with(
        in_channels=2,
        out_channels=2,
        use_conditioning=True,
        window_size=3,
        mlp_ratio=2.5,
        use_flash_attention=False,
        timestep_embed_dim=16,
        spatial_dim=3,
        hidden_size=32,
        depth=2,
        num_heads=4,
        patch_size=2,
    )


def test_app_model_respects_explicit_out_channels_and_conditioning():
    app = WiDiTApp()
    built_model = torch.nn.Linear(1, 1)

    with patch("widit.WiDiT", return_value=built_model) as widit:
        model = app.model(
            use_diffusion=True,
            use_conditioning=False,
            out_channels=7,
            hidden_size=32,
            depth=2,
            num_heads=4,
            patch_size=2,
        )

    assert model is built_model
    assert widit.call_args.kwargs["out_channels"] == 7
    assert widit.call_args.kwargs["use_conditioning"] is False


def test_app_model_uses_preset_instantiator():
    app = WiDiTApp()
    built_model = torch.nn.Linear(1, 1)
    preset_instantiator = Mock(return_value=built_model)

    with patch("widit.PRESETS", {"tiny": preset_instantiator}):
        model = app.model(
            preset="tiny",
            use_diffusion=False,
            in_channels=1,
            window_size=5,
            mlp_ratio=3.0,
            use_flash_attention=False,
            timestep_embed_dim=8,
        )

    assert model is built_model
    preset_instantiator.assert_called_once_with(
        in_channels=1,
        out_channels=1,
        use_conditioning=False,
        window_size=5,
        mlp_ratio=3.0,
        use_flash_attention=False,
        timestep_embed_dim=8,
    )


def test_app_model_rejects_unknown_preset():
    app = WiDiTApp()

    with pytest.raises(AssertionError, match="not in PRESETS"):
        app.model(preset="missing")


def test_app_model_unet_passes_constructor_arguments():
    app = WiDiTApp()
    built_model = torch.nn.Conv2d(1, 1, 1)

    with patch("widit.Unet", return_value=built_model) as unet:
        model = app.model(
            unet=True,
            use_diffusion=True,
            use_conditioning=False,
            in_channels=2,
            out_channels=4,
            dim=3,
            filters=16,
            kernel=5,
            layers=6,
            timestep_embed_dim=32,
        )

    assert model is built_model
    unet.assert_called_once_with(
        in_channels=2,
        out_channels=4,
        filters=16,
        kernel_size=5,
        layers=6,
        spatial_dim=3,
        use_conditioning=False,
        timestep_embed_dim=32,
    )


def test_app_model_verbose_prints_summary(capsys):
    app = WiDiTApp()
    built_model = torch.nn.Linear(2, 1)

    with patch("widit.WiDiT", return_value=built_model):
        model = app.model(
            use_diffusion=False,
            hidden_size=32,
            depth=2,
            num_heads=4,
            patch_size=2,
            verbose=True,
        )

    captured = capsys.readouterr()
    assert model is built_model
    assert "Model:" in captured.out
    assert "Model Summary:" in captured.out
    assert "Model has 3 parameters" in captured.out
    assert "Model has 3 trainable parameters" in captured.out


def test_app_datasets_is_not_implemented_on_base_class():
    app = WiDiTApp()

    with pytest.raises(NotImplementedError, match="Datasets method not yet implemented"):
        app.datasets()


def test_app_predict_is_not_implemented_on_base_class():
    app = WiDiTApp()

    with pytest.raises(NotImplementedError, match="Prediction not yet implemented"):
        app.predict()


def test_app_dataloaders_builds_loaders_from_datasets():
    app = WiDiTApp()
    training_dataset = TensorDataset(torch.arange(4).float().unsqueeze(1), torch.arange(4).float().unsqueeze(1))
    validation_dataset = TensorDataset(torch.arange(2).float().unsqueeze(1), torch.arange(2).float().unsqueeze(1))
    app.datasets = Mock(return_value=(training_dataset, validation_dataset))

    training_dataloader, validation_dataloader = app.dataloaders(
        batch_size=2,
        num_workers=0,
    )

    app.datasets.assert_called_once_with()
    assert training_dataloader.dataset is training_dataset
    assert training_dataloader.batch_size == 2
    assert training_dataloader.drop_last is False
    assert training_dataloader.num_workers == 0
    assert validation_dataloader.dataset is validation_dataset
    assert validation_dataloader.batch_size == 2
    assert validation_dataloader.drop_last is False
    assert validation_dataloader.num_workers == 0


def test_app_dataloaders_allows_missing_validation_dataset():
    app = WiDiTApp()
    training_dataset = TensorDataset(torch.arange(4).float().unsqueeze(1), torch.arange(4).float().unsqueeze(1))
    app.datasets = Mock(return_value=(training_dataset, None))

    training_dataloader, validation_dataloader = app.dataloaders(
        batch_size=2,
        num_workers=0,
    )

    assert training_dataloader.dataset is training_dataset
    assert validation_dataloader is None


def test_app_train_builds_model_dataloaders_and_calls_training(tmp_path):
    app = WiDiTApp()
    model = torch.nn.Linear(1, 1)
    training_dataloader = object()
    validation_dataloader = object()
    app.model = Mock(return_value=model)
    app.dataloaders = Mock(return_value=(training_dataloader, validation_dataloader))

    with patch("widitapp.training.train") as train:
        app.train(
            epochs=3,
            log_every=7,
            learning_rate=0.01,
            results_dir=tmp_path,
            use_diffusion=False,
            wandb=True,
            run_name="unit-run",
            batch_size=4,
        )

    app.model.assert_called_once_with(
        use_diffusion=False,
        batch_size=4,
    )
    app.dataloaders.assert_called_once_with(
        batch_size=4,
    )
    train.assert_called_once_with(
        model=model,
        training_dataloader=training_dataloader,
        validation_dataloader=validation_dataloader,
        results_dir=tmp_path,
        use_diffusion=False,
        learning_rate=0.01,
        epochs=3,
        log_every=7,
        run_name="unit-run",
        wandb_logging=True,
        wandb_project="WiDiTApp",
        loss_fn=ANY,
        metrics=ANY,
        resume=False,
        checkpoint_every=0,
        precision="fp16",
        max_consecutive_skips=100,
        max_grad_norm=0.0,
    )
    assert isinstance(train.call_args.kwargs["loss_fn"], torch.nn.MSELoss)
    assert set(train.call_args.kwargs["metrics"]) == {"mse", "smoothl1"}


@pytest.mark.parametrize("use_diffusion", [False, True])
def test_app_train_forwards_subclass_loss_options(use_diffusion):
    from cluey import method

    class CustomApp(WiDiTApp):
        @method
        def loss(self, penalty: float = 0.25, use_diffusion: bool = True):
            self.received = (penalty, use_diffusion)
            return torch.nn.SmoothL1Loss(beta=penalty)

    from cluey.testing import CliRunner

    help_result = CliRunner().invoke(CustomApp().tools_app, ["train", "--help"])
    assert help_result.exit_code == 0, help_result.output
    assert "--penalty" in help_result.output

    app = CustomApp()
    app.model = Mock(return_value=torch.nn.Linear(1, 1))
    app.dataloaders = Mock(return_value=(object(), None))
    with patch("widitapp.training.train") as train:
        app.train(use_diffusion=use_diffusion, penalty=0.75)
    assert app.received == (0.75, use_diffusion)
    key = "diffusion_loss_fn" if use_diffusion else "loss_fn"
    assert train.call_args.kwargs[key].beta == 0.75


def test_default_app_loss():
    app = WiDiTApp()
    assert app.loss() is None
    assert isinstance(app.loss(use_diffusion=False), torch.nn.MSELoss)
    assert isinstance(app.loss(use_diffusion=False, loss_fn="smoothl1"), torch.nn.SmoothL1Loss)


# def test_app_train_requires_cuda(monkeypatch):
#     app = WiDiTApp()

#     def _no_cuda():
#         return False

#     monkeypatch.setattr(torch.cuda, "is_available", _no_cuda)

#     with pytest.raises(AssertionError, match="requires at least one GPU"):
#         app.train(
#             epochs=1,
#             use_diffusion=False,
#             dim=2,
#             in_channels=1,
#             hidden_size=64,
#             depth=1,
#             num_heads=4,
#             patch_size=2,
#             window_size=4,
#             mlp_ratio=2.0,
#             use_flash_attention=False,
#             batch_size=1,
#             num_workers=0,
#         )


@pytest.mark.parametrize("use_diffusion", [False, True])
def test_app_metrics_inheritance_and_cli_forwarding(use_diffusion):
    from cluey import method
    from cluey.testing import CliRunner

    class ChildApp(WiDiTApp):
        @method("super")
        def metrics(self, metric_beta: float = 0.5, **kwargs):
            result = super().metrics(**kwargs)
            result["custom"] = torch.nn.SmoothL1Loss(beta=metric_beta)
            return result

    app = ChildApp()
    defaults = WiDiTApp().metrics(use_diffusion=use_diffusion)
    assert set(defaults) == (set() if use_diffusion else {"mse", "smoothl1"})
    app.model = Mock(return_value=torch.nn.Linear(1, 1))
    app.dataloaders = Mock(return_value=(object(), None))
    with patch("widitapp.training.train") as train:
        result = CliRunner().invoke(app.tools_app, [
            "train", "--metric-beta", "0.75",
            "--use-diffusion" if use_diffusion else "--no-use-diffusion",
        ])
    assert result.exit_code == 0, (result.output, result.exception)
    metrics = train.call_args.kwargs["metrics"]
    assert set(metrics) == set(defaults) | {"custom"}
    assert metrics["custom"].beta == 0.75
    assert set(WiDiTApp().metrics(use_diffusion=use_diffusion)) == set(defaults)


def _build_with_mocked_widit(**options):
    app = WiDiTApp()
    instantiator = Mock(return_value=torch.nn.Linear(1, 1))
    with patch("widit.WiDiT", instantiator):
        app.model(dim=2, use_diffusion=True, hidden_size=32, depth=1, num_heads=2, **options)
    return instantiator.call_args.kwargs


def test_app_model_leaves_head_options_to_widit_by_default():
    kwargs = _build_with_mocked_widit()
    assert not {"head_channels", "head_layers", "head_linear", "head_modulation"} & set(kwargs)


def test_app_model_passes_head_options():
    kwargs = _build_with_mocked_widit(head_channels=128, head_layers=3, head_linear=False, head_modulation=False)
    assert kwargs["head_modulation"] is False
    assert kwargs["head_channels"] == 128
    assert kwargs["head_layers"] == 3
    assert kwargs["head_linear"] is False


def test_app_model_passes_head_options_to_preset():
    app = WiDiTApp()
    preset_instantiator = Mock(return_value=torch.nn.Linear(1, 1))
    with patch("widit.PRESETS", {"tiny": preset_instantiator}):
        app.model(preset="tiny", use_diffusion=False, head_layers=2)
    assert preset_instantiator.call_args.kwargs["head_layers"] == 2
    assert "head_channels" not in preset_instantiator.call_args.kwargs


def test_app_model_builds_widit_with_head_options():
    import widit

    if "head_layers" not in widit.WiDiT.__init__.__code__.co_varnames:
        pytest.skip("installed widit has no head_layers option")
    model = WiDiTApp().model(
        dim=2, use_diffusion=True, hidden_size=32, depth=1, num_heads=2, window_size=4,
        use_flash_attention=False, head_channels=16, head_layers=2, head_linear=True,
    )
    assert model.head_channels == 16
    assert model.head_layers == 2
    assert model.output_linear is not None


def test_app_train_cli_has_precision_and_skip_limit():
    from cluey.testing import CliRunner

    result = CliRunner().invoke(WiDiTApp().tools_app, ["train", "--help"])
    assert result.exit_code == 0, result.output
    assert "--precision" in result.output
    assert "--max-consecutive-skips" in result.output
    assert "--max-grad-norm" in result.output

from typing import Sequence
from pathlib import Path
from cluey import Cluey, main, tool, method


class WiDiTApp(Cluey):
    @method
    def model(
        self,
        checkpoint: Path = None,
        dim: int = 2,
        unet: bool = False,
        in_channels: int = 1,
        out_channels: int = None,
        use_diffusion: bool = True,
        use_conditioning: bool = None,
        verbose: bool = False,
        preset: str = "",
        hidden_size: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        patch_size: int = 2,
        window_size: int = 4,
        mlp_ratio: float = 4.0,
        filters: int = 64,
        kernel: int = 3,
        layers: int = 4,
        use_flash_attention: bool = True,
        timestep_embed_dim: int = None,
        head_channels: int = None,
        head_layers: int = None,
        head_linear: bool = None,
        head_modulation: bool = None,
        **kwargs,
    ):
        if "spatial_dim" in kwargs:
            dim = kwargs.pop("spatial_dim")
        if "spatial_dims" in kwargs:
            dim = kwargs.pop("spatial_dims")

        if use_conditioning is None:
            use_conditioning = use_diffusion

        if out_channels is None:
            out_channels = 1 + int(use_diffusion)

        # If a checkpoint is provided, load the model from the checkpoint instead of building a new one
        if checkpoint is not None:
            from widit import load_model

            model = load_model(checkpoint)

            # TODO: Add some checks to make sure the loaded model is compatible with the provided parameters (e.g. in_channels, out_channels, etc.)

            return model

        if unet:
            from widit import Unet

            return Unet(
                in_channels=in_channels,
                out_channels=out_channels,
                filters=filters,
                kernel_size=kernel,
                layers=layers,
                spatial_dim=dim,
                use_conditioning=use_conditioning,
                timestep_embed_dim=timestep_embed_dim,
            )

        from widit import WiDiT, PRESETS

        model_kwargs: dict = {}

        if preset:
            assert preset in PRESETS, f"Model '{preset}' not in PRESETS: {list(PRESETS.keys())}"
            instantiator = PRESETS[preset]
        else:
            instantiator = WiDiT
            model_kwargs = dict(
                spatial_dim=dim,
                hidden_size=hidden_size,
                depth=depth,
                num_heads=num_heads,
                patch_size=patch_size,
            )

        # Output head capacity and linear path (WiDiT's defaults unless given)
        head_options = dict(
            head_channels=head_channels, head_layers=head_layers, head_linear=head_linear,
            head_modulation=head_modulation,
        )
        model_kwargs.update({key: value for key, value in head_options.items() if value is not None})

        model = instantiator(
            in_channels=in_channels,
            out_channels=out_channels,
            use_conditioning=use_conditioning,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            use_flash_attention=use_flash_attention,
            timestep_embed_dim=timestep_embed_dim,
            **model_kwargs
        )

        if verbose:
            total = sum(p.numel() for p in model.parameters())
            print(f"Model: {instantiator}")
            print(f"Model Summary:\n{model}")
            print(f"Model has {total:,} parameters")
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Model has {trainable:,} trainable parameters")

        return model

    @method
    def datasets(
        self,
        **kwargs,
    ) -> tuple:
        """ Returns training and validation datasets """
        raise NotImplementedError("Datasets method not yet implemented.")

    @method("datasets")
    def dataloaders(
        self,
        num_workers:int = 4,
        batch_size:int = 1,
        **kwargs,
    ):
        from torch.utils.data import DataLoader

        training_dataset, validation_dataset = self.datasets(**kwargs)
        training_dataloader = DataLoader(
            training_dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=True,
        )

        validation_dataloader = None
        if validation_dataset is not None:
            validation_dataloader = DataLoader(
                validation_dataset,
                batch_size=batch_size,
                shuffle=False,
                drop_last=False,
                num_workers=num_workers,
                pin_memory=True,
            )
        
        return training_dataloader, validation_dataloader

    @method
    def loss(self, loss_fn: str = "mse", use_diffusion: bool = True):
        """Build a supervised loss, or an optional extra diffusion image loss.

        Override with ``@method`` to expose custom loss options to ``train``.
        Return a module accepting (prediction, target). For diffusion these
        are the unclipped clean-image estimate and clean target; the returned
        loss is added to the standard diffusion objective. None adds nothing.
        """
        from .training import build_loss_fn

        return None if use_diffusion else build_loss_fn(loss_fn)

    @method
    def metrics(self, use_diffusion: bool = True):
        """Return named validation modules accepting (prediction, target).

        Names omit the ``val/`` prefix. Each module returns a scalar batch
        mean. Diffusion metrics use the unclipped clean-image estimate.
        Extend with ``@method("super")`` and ``super().metrics(**kwargs)``.
        """
        import torch

        if use_diffusion:
            return {}
        return {"mse": torch.nn.MSELoss(), "smoothl1": torch.nn.SmoothL1Loss()}

    @tool("model", "dataloaders", "loss", "metrics")
    def train(
        self,
        epochs: int = 40,
        log_every: int = 100,
        learning_rate: float = 1e-4,
        results_dir: Path = "./results",
        use_diffusion: bool = True,
        wandb: bool = False,
        wandb_project: str = "",
        run_name: str = "",
        resume: bool = False,
        checkpoint_every: int = 0,
        precision: str = "fp16",
        max_consecutive_skips: int = 100,
        max_grad_norm: float = 0.0,
        **kwargs,
    ):
        """Train the model.

        With ``--resume`` training keeps ``checkpoints/last.pt`` in the run's directory and, if it
        exists, continues from it, so a long training can be split over several jobs that each
        run the same command. ``last.pt`` is written at the end of every epoch, every
        ``--checkpoint-every`` optimizer steps (0: only at epoch ends), and when the process gets
        SIGUSR1 or SIGTERM, after which training stops. Needs ``--run-name``.

        ``--max-consecutive-skips`` stops training with an error when that many batches in a row
        are skipped (non-finite or out of GPU memory; 0: never).
        ``--max-grad-norm`` clips the gradients to that total norm before each step (0: no clipping).
        ``--precision bf16`` uses bfloat16 mixed precision, which has the range of fp32 and so
        cannot overflow the way fp16 can (fp16 activations above 65504 become infinite).
        """

        from .training import train

        model = self.model(use_diffusion=use_diffusion, **kwargs)

        wandb_project = wandb_project or str(self.__class__.__name__)

        training_dataloader, validation_dataloader = self.dataloaders(**kwargs)
        criterion = self.loss(use_diffusion=use_diffusion, **kwargs)
        loss_kwargs = (
            {"diffusion_loss_fn": criterion}
            if use_diffusion else {"loss_fn": criterion}
        )
        train(
            model=model,
            training_dataloader=training_dataloader,
            validation_dataloader=validation_dataloader,
            results_dir=results_dir,
            use_diffusion=use_diffusion,
            learning_rate=learning_rate,
            epochs=epochs,
            log_every=log_every,
            run_name=run_name,
            wandb_logging=wandb,
            wandb_project=wandb_project,
            metrics=self.metrics(use_diffusion=use_diffusion, **kwargs),
            resume=resume,
            checkpoint_every=checkpoint_every,
            precision=precision,
            max_consecutive_skips=max_consecutive_skips,
            max_grad_norm=max_grad_norm,
            **loss_kwargs,
        )

    @main
    def predict(
        self,
        **kwargs,
    ):
        """ Makes predictions """
        raise NotImplementedError("Prediction not yet implemented.")

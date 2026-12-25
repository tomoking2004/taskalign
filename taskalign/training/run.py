"""One training run, and the settings that decide it.

Two scripts train: `train.py` runs every arm at each seed of a batch of the experiment the
study reports, and `sweep.py` varies a setting that experiment fixed, or trains its arms
again. They must build the run the same way or their numbers cannot be put on the same
axis, so the building is here and neither script has its own copy.

`Settings` carries every choice a run is decided by beyond which arm and seed it is. Its
defaults are the reported experiment's values, so a sweep states only what it changes and
the rest is visibly the same as what it is being compared against.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Any

from train4all import DashboardConfig, Phase
from train4all.utils import empty_cuda_cache

from ..config import cfg
from ..data import build_gqa_dataloader
from ..models import Size, build_smolvlm
from ..utils import make_run_id
from .logit_scale import INIT_SCALE
from .trainer import Arm, Pruning, Subspace, Tracker, Trainer

__all__ = ["Settings", "run_training"]


@dataclass(frozen=True)
class Settings:
    """What one run is, apart from its arm and seed. Defaults are the reported experiment.

    `debug` is not a setting of the experiment but a way to prove the wiring before
    committing hours to it: it shrinks every split so a run finishes in minutes, and
    marks the run directory so a smoke test can never be mistaken for a measurement.
    It keeps enough of the report set for the analyses to read a trial run as they will
    read the real one — the probes want a dozen signatures with ten questions apiece.
    """

    model_size: Size = "500M"
    layers: tuple[int, ...] = (16,)
    # The prompt positions aligned, counted back from the prompt's end: -1 is the last
    # prompt token, where the reported experiment aligns.
    positions: tuple[int, ...] = (-1,)
    align_weight: float = 0.1
    # The width of the fixed subspace the alignment is confined to (docs §8.5, third step).
    # `None` aligns the whole vector, as the reported experiment does; a width asks
    # `run_training` for a basis of that width.
    align_subspace: int | None = None
    # The width of a subspace measured again while the run trains, from its own weights
    # (§8.5, fourth step): the aligned arms align inside it, and the baseline records it.
    # `None` measures nothing; a width asks `run_training` for a tracker of that width.
    track_subspace: int | None = None
    # How many training steps apart it is measured, the first at step 1. 500 is §8.5's:
    # 59 measurements in the epoch of 29,441 steps, adding eight to ten minutes to a run.
    track_every: int = 500
    # The share of the language model's attention heads and MLP neurons kept in every block
    # (§8.6). `None` trains the whole model; a share asks `run_training` for the masks.
    keep: float | None = None
    epochs: int = 1
    batch_size: int = 32
    learning_rate: float = 1e-5
    max_grad_norm: float = 1.0
    accumulation_steps: int = 1
    samples_per_signature: int = 2
    train_limit: int | None = None
    val_limit: int | None = 2048
    testdev_limit: int | None = None
    debug: bool = False

    def as_debug(self) -> Settings:
        """The same settings cut down to a smoke test.

        A smoke test trains a handful of steps, so a tracked subspace is measured every
        second one: often enough to replace it, and to record how far it moved, more than
        once.
        """
        return replace(
            self, debug=True, batch_size=8, train_limit=64, val_limit=64, testdev_limit=1024,
            track_every=2,
        )


def run_training(
    arm: Arm,
    seed: int,
    settings: Settings,
    *,
    timestamp: str,
    variant: str = "",
    subspace: Subspace | None = None,
    tracker: Tracker | None = None,
    pruning: Pruning | None = None,
) -> None:
    """Train one arm at one seed, and leave a run directory and a snapshot behind.

    Everything is built fresh here — model, loaders, trainer. That is what makes the
    comparison legitimate: a reused sampler would carry its epoch counter into the next
    run and feed it different batches, and reused weights would not be a fresh start.
    Built this way, runs sharing a seed see exactly the same data in exactly the same
    order whatever else differs, so a difference between them is a difference of setting
    rather than of draw — and that holds across experiments, not only within one.

    `subspace` is the basis the settings' `align_subspace` asks for. It is handed in
    rather than built here, because it comes from another run's weights, and which run
    that is belongs to the experiment, not to the machinery. `tracker` is what measures
    the subspace the settings' `track_subspace` asks for, handed in for the same reason:
    what it measures belongs to the analyses. `pruning` is what the settings' `keep` asks
    for, handed in because which components to keep is measured by the analyses too.
    """
    width = None if subspace is None else subspace.basis.size(1)
    if width != settings.align_subspace:
        raise ValueError(
            f"The settings align inside a subspace of width {settings.align_subspace}, "
            f"and the basis handed in is {width} wide."
        )
    tracked = None if tracker is None else tracker.width
    if tracked != settings.track_subspace:
        raise ValueError(
            f"The settings track a subspace of width {settings.track_subspace}, "
            f"and the tracker handed in measures one {tracked} wide."
        )
    kept = None if pruning is None else pruning.keep
    if kept != settings.keep:
        raise ValueError(
            f"The settings keep a share {settings.keep} of the components, and the pruning "
            f"handed in keeps {kept}."
        )
    name = f"{variant}_{arm}_seed{seed}" if variant else f"{arm}_seed{seed}"
    run_id = make_run_id(name, debug=settings.debug, ts=timestamp)

    vlm, processor = build_smolvlm(
        settings.model_size, layers=settings.layers, positions=settings.positions
    )
    if pruning is not None:
        vlm.prune(pruning.heads, pruning.neurons)
    dashboard = DashboardConfig(open_on_start=cfg.opens_dashboard)
    trainer = Trainer(
        vlm, processor,
        arm=arm,
        align_weight=settings.align_weight,
        init_scale=INIT_SCALE,
        align_subspace=subspace,
        track_subspace=tracker,
        track_every=settings.track_every,
        pruning=pruning,
        num_epochs=settings.epochs,
        batch_size=settings.batch_size,
        learning_rate=settings.learning_rate,
        max_grad_norm=settings.max_grad_norm,
        accumulation_steps=settings.accumulation_steps,
        monitor="accuracy",
        monitor_mode="max",
        device=cfg.device,
        seed=seed,
        run_dir=cfg.runs_root / run_id,
        # Everything the run produced except the weights, mirrored after every epoch and
        # again after the final evaluation. The checkpoints are nearly all of a run
        # directory's bytes, and the part every later question is asked of — the metrics,
        # the predictions, the representations, the log — is a rounding error beside them.
        # Dropping them is what leaves a copy small enough to keep for every run at once.
        run_snapshot_dir=cfg.snapshots_root / run_id,
        # The dashboard's keepalive thread writes its data through a temporary that is gone
        # a moment later (train4all's `Dashboard._atomic_write`). A mirror that lists it and
        # then goes to copy it stops the run.
        run_snapshot_exclude=["checkpoints", f"{dashboard.data_filename}.{os.getpid()}.tmp"],
        record_step_metrics=True,
        pbar_metric_names=["accuracy", "loss"],
        debug_mode=settings.debug,
        use_dashboard=True,
        dashboard_config=dashboard,
        gqa_questions_path=cfg.gqa.testdev_questions,
    )

    loader_kwargs: dict[str, Any] = {
        "images_dir": cfg.gqa.images,
        "processor": processor,
        "batch_size": settings.batch_size,
        "with_labels": True,
        "num_workers": cfg.num_workers,
        "seed": seed,
        "logger": trainer.logger,
    }
    train_loader = build_gqa_dataloader(
        cfg.gqa.train_questions,
        group_by_signature=True,
        samples_per_signature=settings.samples_per_signature,
        min_samples_per_signature=settings.samples_per_signature,
        require_program=True,
        limit=settings.train_limit,
        **loader_kwargs,
    )
    train_eval_loader = build_gqa_dataloader(
        cfg.gqa.train_questions, limit=settings.val_limit, **loader_kwargs
    )
    val_loader = build_gqa_dataloader(
        cfg.gqa.val_questions, limit=settings.val_limit, **loader_kwargs
    )
    testdev_loader = build_gqa_dataloader(
        cfg.gqa.testdev_questions, limit=settings.testdev_limit, **loader_kwargs
    )

    # What reproducing this run needs and no trainer argument carries — what this VLM is,
    # and the loaders' settings, neither of which the trainer is constructed with.
    trainer.update_checkpoint_extras({
        "checkpoint": vlm.checkpoint,
        "layers": vlm.layers,
        "positions": vlm.positions,
        "attn_implementation": vlm.attn_implementation,
        "samples_per_signature": settings.samples_per_signature,
        "align_subspace": None if subspace is None else subspace.describe(),
        "track_subspace": None if tracker is None else tracker.describe(settings.track_every),
        "pruning": None if pruning is None else pruning.describe(),
        "limits": {
            "train": settings.train_limit,
            "val": settings.val_limit,
            "testdev": settings.testdev_limit,
        },
    })

    trainer.train(
        Phase("train", train_loader, training=True),
        Phase("train_eval", train_eval_loader),
        Phase("val", val_loader),
    )

    # Free the parsed question sets before test() forks its workers: each child inherits
    # them copy-on-write, and refcounting alone dirties enough pages to copy them per
    # worker — which is what exhausted the host here. The trainer holds no reference to a
    # phase once train() returns, so these are the last ones.
    del train_loader, train_eval_loader, val_loader
    empty_cuda_cache()

    trainer.test(Phase("testdev", testdev_loader), use_best=True)

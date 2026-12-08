"""Studio checkpoint and pause hooks for the pinned v5 trainer."""

import json
import os
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

from model_profiles import V5_MODEL, upstream_path


class TrainingPaused(Exception):
    """Leave the upstream loop after a complete optimizer step has been saved."""


def portable_config(cfg):
    # The manifest content is checked separately. These paths change across PCs.
    return replace(cfg, manifest_path="manifest.jsonl", output_dir="output")


def install(trainer, prefix):
    import torch
    from irodori_tts.speaker_inversion import speaker_inversion_state_dict
    from irodori_tts.training.checkpoints import DATALOADER_STATE_KEY
    from irodori_tts.training.data import select_dataloader_state_for_rank
    from irodori_tts.training.model_setup import ResumePosition
    from safetensors.torch import save_file

    from irodori import studio_state

    state_dir = os.environ["STUDIO_STATE_DIR"]
    pause_file = Path(os.environ["STUDIO_PAUSE_FILE"])
    state_path = os.environ.get("STUDIO_RESUME_STATE")
    context = json.loads(os.environ["STUDIO_CONTEXT"])

    class StudioTrainer(trainer.Trainer):
        def __init__(self, **kwargs):
            cfg = kwargs["train_cfg"]
            if not cfg.speaker_inversion_enabled or kwargs["dist_ctx"].distributed:
                raise ValueError("Studioのv5学習は単一GPUのSpeaker Inversion専用です。")
            data = kwargs["data"]
            # The epoch-seeded length sampler is independent of this generator.
            # Recreating the loader iterator must not draw from the model's RNG.
            data.loader.generator = torch.Generator().manual_seed(cfg.seed)
            if state_path:
                state = studio_state.restore(
                    state_path, kwargs["training_model"].raw_model, kwargs["optimizer"],
                    kwargs["scheduler"], kwargs["model_cfg"], portable_config(cfg),
                )
                runtime = state["runtime"]
                position = ResumePosition(
                    step=state["step"],
                    epoch=runtime["sampler_epoch"],
                    epochs_started=runtime["epoch"],
                    epoch_step=runtime["epoch_step"],
                    loader_state_restored=True,
                    cumulative_target_frames=runtime.get("cumulative_target_frames", 0),
                )
                data.train_dataset.epoch = position.epoch
                if data.train_sampler is not None:
                    data.train_sampler.set_epoch(position.epoch)
                loader_state = select_dataloader_state_for_rank(
                    {DATALOADER_STATE_KEY: state["dataloader"]},
                    distributed=False, rank=0, world_size=1,
                )
                data.loader.load_state_dict(loader_state)
                data.loader.generator.set_state(state["dataloader"]["studio_generator"])
                kwargs["start"] = position
                kwargs["progress"].update(position.step)
                print(f"[Studio] v5学習を step={position.step} から再開します。", flush=True)
                studio_state.restore_rng(state["rng"])
            super().__init__(**kwargs)

        def _save_checkpoint(self, path, dataloader_state, runtime_state):
            if path.name.startswith("checkpoint_"):
                path = path.with_name(prefix + path.name[len("checkpoint"):])
            path.parent.mkdir(parents=True, exist_ok=True)
            # These are detached FP32 CPU copies of the learned tokens. Reading a
            # safetensors file then overwriting it keeps its storage memory-mapped
            # on Windows, which fails with os error 1224.
            embedding = speaker_inversion_state_dict(self.raw_model)
            with tempfile.NamedTemporaryFile(
                dir=path.parent, prefix="." + path.name + ".", suffix=".tmp", delete=False,
            ) as handle:
                temporary = Path(handle.name)
            try:
                save_file(embedding, str(temporary), metadata={
                    "studio_model_variant": V5_MODEL,
                    "studio_base_sha256": context["base_sha256"],
                })
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            dataloader_state["studio_generator"] = self.data.loader.generator.get_state()
            studio_state.save(
                state_dir, self.raw_model, self.optimizer, self.scheduler, self.step,
                self.model_cfg, portable_config(self.train_cfg), dataloader_state, runtime_state,
            )
            print(f"[Studio] 話者埋め込みを保存: {path}", flush=True)

        def _optimizer_step(self):
            values = super()._optimizer_step()
            if pause_file.exists() and self.step < self.train_cfg.max_steps:
                self._save_checkpoint(
                    self.output_dir / "checkpoint_pause.speaker.safetensors", *self._resume_state()
                )
                Path(str(pause_file) + ".complete").write_text(str(self.step), encoding="utf-8")
                raise TrainingPaused
            return values

    trainer.Trainer = StudioTrainer


if __name__ == "__main__":
    sys.path.insert(0, str(upstream_path(Path(__file__).resolve().parent, V5_MODEL)))
    import train

    from engine import validate_name

    install(train, validate_name(os.environ.get("STUDIO_OUTPUT_PREFIX", "checkpoint")) or "checkpoint")
    try:
        train.main()
    except TrainingPaused:
        pass

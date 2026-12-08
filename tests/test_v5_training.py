"""Cover the v5 project migration and the Studio trainer end to end."""

import json
import os
import subprocess
from pathlib import Path

import pytest

import engine
from model_profiles import V5_MODEL, model_profile, upstream_path
from setup_client import environment_python
from training_config import make_config

ROOT = Path(__file__).resolve().parents[1]


def test_v5_config_and_clip_limit():
    profile = model_profile(V5_MODEL)
    model = {key: profile[key] for key in ("model_dim", "num_layers", "text_tokenizer_repo")}
    model.update(latent_dim=32, prefix_dim=768, speaker_dim=768, use_duration_predictor=True)
    metadata = {"config_json": json.dumps(model)}
    defaults = {"max_text_len": 1024}
    settings = dict(model_variant=V5_MODEL, batch_size=1, accumulation=1, steps=10, lr=0.01)
    sampling = {"max_clip_frames": 1500}
    records = [{"text": "テスト", "num_frames": 1500}]
    config = make_config(metadata, set(model), defaults, records, settings, 4, sampling)
    assert config["model"] == model
    assert config["sampling"] == sampling
    assert "max_latent_steps" not in config["train"]
    assert config["train"]["speaker_inversion_enabled"]
    records[0]["num_frames"] += 1
    with pytest.raises(ValueError, match="60秒"):
        make_config(metadata, set(model), defaults, records, settings, 4, sampling)


def test_legacy_project_trains_v5_from_edited_media(tmp_path, monkeypatch):
    import app

    monkeypatch.setattr(engine, "JOBS", tmp_path)
    source = tmp_path / "source.wav"
    source.touch()
    args = [5, 10, "large-v3", "cpu", "ja", "", 10, 0.01, 1, 1,
            "v4.safetensors", "v4.speaker.safetensors", "声"]
    settings = app.settings(*args)
    settings.pop("model_variant")
    job_id = engine.create_job([source], settings)
    job = engine.resolve_job(job_id)
    stages = []
    monkeypatch.setattr(engine, "save_table", lambda *_: None)

    def run_stage(project_id, stage):
        assert project_id == job_id
        saved = engine.read(job / "settings.json")
        assert saved["model_variant"] == V5_MODEL
        assert saved["checkpoint"] == saved["initial_embedding"] == ""
        assert saved["sources"] == settings["sources"]
        stages.append(stage)
        yield stage

    monkeypatch.setattr(engine, "run_stage", run_stage)
    final = tmp_path / "声_final.speaker.safetensors"
    final.touch()
    monkeypatch.setattr(engine, "final_embedding", lambda _: final)
    updates = list(app.train_existing(job_id, [], *args, V5_MODEL))
    assert stages == ["encode", "train"]
    assert "完了" in updates[-1][0]


def test_v5_cpu_training_pause_resume_and_warm_start(tmp_path):
    upstream = upstream_path(ROOT, V5_MODEL)
    python = environment_python(upstream)
    if not python.is_file():
        pytest.skip("v5 backend is not installed")
    fixture = r"""
import json, sys
from pathlib import Path
from dataclasses import asdict
import torch, yaml
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from tests.support import save_tiny_backbone, tiny_config, TINY_VOCAB
from irodori_tts.model import TextToLatentRFDiT
from irodori_tts.checkpoint import build_export_metadata

root = Path(sys.argv[1])
tok = Tokenizer(models.WordLevel({token: i for i, token in enumerate(TINY_VOCAB)}, unk_token="x"))
tok.pre_tokenizer = pre_tokenizers.Whitespace()
tokenizer = root / "tokenizer"
PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", bos_token="<bos>",
                        unk_token="x").save_pretrained(tokenizer)
save_tiny_backbone(tokenizer)
cfg = tiny_config(text_tokenizer_repo=str(tokenizer), use_duration_predictor=True)
model = TextToLatentRFDiT(cfg)
metadata = build_export_metadata(asdict(cfg), model.pretrained_text_backbone.config_dict)
save_file(model.state_dict(), str(root / "base.safetensors"), metadata=metadata)
rows = []
for index, frames in enumerate([28, 36]):
    torch.save(torch.randn(frames, 4), root / f"{index}.pt")
    rows.append(dict(text="<slow>a b</slow>", latent_path=f"{index}.pt", num_frames=frames))
(root / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
train = dict(batch_size=1, num_workers=0, precision="fp32", max_steps=4, log_every=1,
             save_every=2, optimizer="adamw", speaker_inversion_enabled=True,
             gradient_checkpointing=True, length_bucket_enabled=True,
             dataloader_cuda_prefetch=False, valid_ratio=0.0, valid_every=0, progress=False)
(root / "config.yaml").write_text(yaml.safe_dump(dict(model=asdict(cfg), train=train)))
"""
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "1", "PYTHONPATH": str(upstream)}

    def run(*args, environment=env):
        result = subprocess.run(
            [str(python), *map(str, args)], cwd=upstream, env=environment,
            capture_output=True, text=True, timeout=90,
        )
        assert result.returncode == 0, result.stdout + result.stderr

    run("-c", fixture, tmp_path)
    pause = tmp_path / "pause.request"

    def train(name, manifest=tmp_path / "manifest.jsonl", *, resume=None, initial=None):
        out = tmp_path / name
        run_env = {**env, "STUDIO_STATE_DIR": str(out), "STUDIO_PAUSE_FILE": str(pause),
                   "STUDIO_OUTPUT_PREFIX": "話者", "STUDIO_CONTEXT": '{"base_sha256":"test"}'}
        if resume:
            run_env["STUDIO_RESUME_STATE"] = str(resume)
        args = ["--speaker-inversion-init-embedding", str(initial)] if initial else []
        run(ROOT / "v5_trainer.py", "--config", tmp_path / "config.yaml", "--manifest",
            manifest, "--init-checkpoint", tmp_path / "base.safetensors", "--output-dir",
            out, "--device", "cpu", *args, environment=run_env)
        return out

    uninterrupted = train("uninterrupted")
    pause.touch()
    paused = train("interrupted")
    assert pause.with_suffix(".request.complete").read_text() == "1"
    pause.unlink()
    relocated = tmp_path / "relocated.jsonl"
    relocated.write_bytes((tmp_path / "manifest.jsonl").read_bytes())
    resumed = train("resumed", relocated, resume=paused / "resume_state.pt")
    original = uninterrupted / "話者_final.speaker.safetensors"
    restored = resumed / original.name
    from safetensors import safe_open

    with safe_open(original, framework="np") as a, safe_open(restored, framework="np") as b:
        assert a.metadata() == b.metadata() == {
            "studio_model_variant": V5_MODEL, "studio_base_sha256": "test",
        }
        assert (a.get_tensor(a.keys()[0]) == b.get_tensor(b.keys()[0])).all()
    assert (train("additional", initial=restored) / original.name).is_file()

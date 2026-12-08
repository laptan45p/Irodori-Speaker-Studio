"""Cover the v5 project migration and the Studio trainer end to end."""

import json
import os
import subprocess
from pathlib import Path

import pytest

import engine
from model_profiles import V5_MODEL, model_profile, upstream_path
from setup_client import environment_python
from training_config import checkpoint_model, make_config

ROOT = Path(__file__).resolve().parents[1]


def test_v5_config_and_clip_limit():
    profile = model_profile(V5_MODEL)
    model = {key: profile[key] for key in ("model_dim", "num_layers", "text_tokenizer_repo")}
    model.update(latent_dim=32, prefix_dim=768, speaker_dim=768, use_duration_predictor=True)
    metadata = {"config_json": json.dumps(model)}
    defaults = {"max_text_len": 1024, "duration_loss_weight": 0.1}
    settings = dict(model_variant=V5_MODEL, batch_size=1, accumulation=1, steps=10, lr=0.01)
    sampling = {"max_clip_frames": 1500}
    records = [{"text": "テスト", "num_frames": 1500}]
    config = make_config(metadata, set(model), defaults, records, settings, 4, sampling)
    assert config["model"] == model
    assert config["sampling"] == sampling
    assert "max_latent_steps" not in config["train"]
    assert config["train"]["speaker_inversion_enabled"]
    assert config["train"]["duration_loss_weight"] == 0.1
    records[0]["num_frames"] += 1
    with pytest.raises(ValueError, match="60秒"):
        make_config(metadata, set(model), defaults, records, settings, 4, sampling)


@pytest.mark.parametrize("key", ["speaker_dim", "prefix_dim"])
def test_v5_rejects_incompatible_checkpoint_dimensions(key):
    profile = model_profile(V5_MODEL)
    model = {name: profile[name] for name in ("model_dim", "num_layers", "text_tokenizer_repo")}
    model.update(latent_dim=32, speaker_dim=768, prefix_dim=768)
    model[key] = 512
    with pytest.raises(ValueError, match="v5-Smallの構成ではありません"):
        checkpoint_model({"config_json": json.dumps(model)}, set(model), V5_MODEL)


def test_failed_v5_training_preserves_legacy_project_and_its_resume_state(tmp_path, monkeypatch):
    import soundfile as sf

    import app

    monkeypatch.setattr(engine, "JOBS", tmp_path / "projects")
    source = tmp_path / "source.wav"
    sf.write(source, [0.1] * 16000, 8000)
    args = [5, 10, "large-v3", "cpu", "ja", "", 10, 0.01, 1, 1,
            "v4.safetensors", "v4.speaker.safetensors", "声"]
    settings = app.settings(*args)
    settings.pop("model_variant")
    job_id = engine.create_job([source], settings)
    job = engine.resolve_job(job_id)
    sf.write(job / "sources/000.wav", [0.1] * 16000, 8000)
    engine.write(job / "rows.json", [
        dict(id="000_00000", use=True, source=0, start=0.0, end=2.0, duration=2.0,
             text="保存済み", confidence=1.0, note=""),
    ])
    engine.save_table(job_id, engine.table(job_id))
    output = job / "output" / "v4-run"
    output.mkdir()
    engine.write(job / "training.json", {"output_dir": str(output), "output_prefix": "声"})
    (output / "resume_state.pt").write_bytes(b"v4 resume state")
    engine.write(output / "resume_info.json", {"step": 750, "target_steps": 3000})
    before = {p.relative_to(job): p.read_bytes() for p in job.rglob("*") if p.is_file()}

    edited = engine.table(job_id)
    edited[0][2] = 0.5
    edited[0][5] = "画面で修正した文字起こし"
    clone_id, name, choices, *_ = app.prepare_existing_training(job_id, edited, *args, V5_MODEL)
    clone = engine.resolve_job(clone_id)
    assert clone_id != job_id
    assert name == "声 (v5-Small)" and choices["value"] == clone_id
    assert engine.table(clone_id)[0][5] == "画面で修正した文字起こし"
    assert sf.info(clone / "clips/000_00000.wav").duration == 1.5
    assert not (clone / "training.json").exists()
    assert not list((clone / "output").iterdir())
    saved = engine.read(clone / "settings.json")
    assert saved["model_variant"] == V5_MODEL
    assert saved["checkpoint"] == saved["initial_embedding"] == ""
    assert saved["sources"] == [str(clone / "input/000_source.wav")]
    assert Path(saved["sources"][0]).is_file()

    stages = []
    def run_stage(project_id, stage):
        assert project_id == clone_id
        stages.append(stage)
        if stage == "train":
            engine.write(clone / "training.json", {
                "model_variant": V5_MODEL,
                "output_dir": str(clone / "output/v5-run"),
            })
            raise RuntimeError("v5の起動に失敗しました")
        yield stage

    monkeypatch.setattr(engine, "run_stage", run_stage)
    updates = list(app.train_existing(clone_id))
    assert stages == ["encode", "train"]
    assert "失敗" in updates[-1][0]
    assert {p.relative_to(job): p.read_bytes() for p in job.rglob("*") if p.is_file()} == before
    assert any(value == job_id and "750/3000" in label for label, value in engine.project_choices())
    assert app.load_selected(job_id, clone_id)[-1] == "v4-Large"

    # A retry from the copy keeps using that project.
    next_args = [*args[:-3], "", "", name]
    assert app.prepare_existing_training(clone_id, engine.table(clone_id), *next_args, V5_MODEL)[0] == clone_id


def test_v5_cpu_training_pause_resume_and_warm_start(tmp_path):
    upstream = upstream_path(ROOT, V5_MODEL)
    python = Path(os.environ.get("IRODORI_V5_TEST_PYTHON", str(environment_python(upstream))))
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
from tests.support import save_tiny_backbone, tiny_model, TINY_VOCAB
from irodori_tts.checkpoint import build_export_metadata

root = Path(sys.argv[1])
tok = Tokenizer(models.WordLevel({token: i for i, token in enumerate(TINY_VOCAB)}, unk_token="x"))
tok.pre_tokenizer = pre_tokenizers.Whitespace()
tokenizer = root / "tokenizer"
PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", bos_token="<bos>",
                        unk_token="x").save_pretrained(tokenizer)
save_tiny_backbone(tokenizer)
model = tiny_model(text_tokenizer_repo=str(tokenizer), use_duration_predictor=True)
cfg = model.cfg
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
             dataloader_cuda_prefetch=False, duration_loss_weight=0.1,
             valid_ratio=0.0, valid_every=0, progress=False)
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
    assert json.loads((uninterrupted / "resume_info.json").read_text())["step"] == 4
    assert not list(uninterrupted.glob(".*.tmp"))
    from safetensors import safe_open

    for filename in ["話者_0000002.speaker.safetensors", "話者_0000004.speaker.safetensors",
                     "話者_final.speaker.safetensors"]:
        with safe_open(uninterrupted / filename, framework="np") as saved:
            assert saved.metadata() == {
                "studio_model_variant": V5_MODEL, "studio_base_sha256": "test",
            }
    pause.touch()
    paused = train("interrupted")
    assert pause.with_suffix(".request.complete").read_text() == "1"
    pause.unlink()
    relocated = tmp_path / "relocated.jsonl"
    relocated.write_bytes((tmp_path / "manifest.jsonl").read_bytes())
    resumed = train("resumed", relocated, resume=paused / "resume_state.pt")
    original = uninterrupted / "話者_final.speaker.safetensors"
    restored = resumed / original.name
    with safe_open(original, framework="np") as a, safe_open(restored, framework="np") as b:
        assert a.metadata() == b.metadata() == {
            "studio_model_variant": V5_MODEL, "studio_base_sha256": "test",
        }
        assert (a.get_tensor(a.keys()[0]) == b.get_tensor(b.keys()[0])).all()
    assert (train("additional", initial=restored) / original.name).is_file()


def test_v5_failed_write_keeps_previous_checkpoint_and_resume_state(tmp_path):
    upstream = upstream_path(ROOT, V5_MODEL)
    python = Path(os.environ.get("IRODORI_V5_TEST_PYTHON", str(environment_python(upstream))))
    if not python.is_file():
        pytest.skip("v5 backend is not installed")
    script = r"""
import json, sys
from pathlib import Path
from types import SimpleNamespace
import torch
import safetensors.torch as st
from safetensors import safe_open
from irodori_tts.config import ModelConfig, TrainConfig
from irodori_tts.speaker_inversion import SpeakerInversionEmbedding
import v5_trainer

root = Path(sys.argv[1])
model = torch.nn.Module()
model.speaker_inversion = SpeakerInversionEmbedding(num_tokens=2, speaker_dim=4, init_std=0.02)
real_save = st.save_file
failure = False
def save(tensors, filename, **kwargs):
    if failure:
        Path(filename).write_bytes(b'incomplete')
        raise OSError('injected serialization failure')
    real_save(tensors, filename, **kwargs)
st.save_file = save
backend = SimpleNamespace(Trainer=object)
v5_trainer.install(backend, '話者')
trainer = backend.Trainer.__new__(backend.Trainer)
trainer.raw_model = model
trainer.optimizer = torch.optim.AdamW(model.parameters())
trainer.scheduler = None
trainer.model_cfg = ModelConfig()
trainer.train_cfg = TrainConfig(speaker_inversion_enabled=True, max_steps=4)
trainer.step = 2
trainer.data = SimpleNamespace(loader=SimpleNamespace(generator=torch.Generator().manual_seed(1)))
path = root / 'checkpoint_pause.speaker.safetensors'
trainer._save_checkpoint(path, {}, {})
target = root / '話者_pause.speaker.safetensors'
before = {p.name: p.read_bytes() for p in root.iterdir() if p.is_file()}
failure = True
try:
    trainer._save_checkpoint(path, {}, {})
except OSError as error:
    assert 'injected' in str(error)
else:
    raise AssertionError('serialization failure was swallowed')
assert {p.name: p.read_bytes() for p in root.iterdir() if p.is_file()} == before
failure = False
trainer.step = 3
trainer._save_checkpoint(path, {}, {})
assert not list(root.glob('.*.tmp'))
assert json.loads((root / 'resume_info.json').read_text())['step'] == 3
with safe_open(target, framework='pt') as saved:
    assert saved.metadata() == {'studio_model_variant':'v5-Small', 'studio_base_sha256':'test'}
    assert torch.equal(saved.get_tensor('speaker_embedding'), model.speaker_inversion.embedding.detach())
"""
    environment = {**os.environ, "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "1",
                   "PYTHONPATH": os.pathsep.join([str(upstream), str(ROOT)]),
                   "STUDIO_STATE_DIR": str(tmp_path), "STUDIO_PAUSE_FILE": str(tmp_path / "pause"),
                   "STUDIO_CONTEXT": '{"base_sha256":"test"}'}
    result = subprocess.run([str(python), "-c", script, str(tmp_path)], cwd=upstream,
                            env=environment, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr

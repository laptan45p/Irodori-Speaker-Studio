"""Heavy work runs in separate processes to release GPU memory between phases."""

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "irodori"
sys.path.insert(0, str(UPSTREAM))
from model_profiles import DEFAULT_MODEL, V5_MODEL, V5_UPSTREAM_COMMIT, model_profile, upstream_path
from segmentation import Word, acoustic_bounds, segment_words


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def split(job):
    import numpy as np
    import soundfile as sf
    from faster_whisper import WhisperModel
    from faster_whisper.audio import decode_audio

    cfg = read_json(job / "settings.json")
    model = WhisperModel(
        cfg["asr_model"],
        device=cfg["asr_device"],
        compute_type="int8" if cfg["asr_device"] == "cpu" else "float16",
    )
    rows, warnings = [], []
    for index, source in enumerate(cfg["sources"]):
        print(f"文字起こし {index + 1}/{len(cfg['sources'])}: {Path(source).name}", flush=True)
        # Decode original at 48kHz for saved clips; ASR separately resamples to 16kHz.
        audio = decode_audio(source, sampling_rate=48000)
        if not len(audio) or not np.isfinite(audio).all():
            raise ValueError(f"空または不正な音声: {source}")
        sf.write(job / "sources" / f"{index:03d}.wav", audio, 48000, subtype="PCM_24")
        segments, _ = model.transcribe(
            source,
            language=cfg["language"] or None,
            word_timestamps=True,
            vad_filter=True,
            beam_size=5,
        )
        words = []
        for segment in segments:
            for w in segment.words or []:
                words.append(Word(w.start, w.end, w.word, w.probability))
        if not words:
            warnings.append(f"{Path(source).name}: 発話を検出できませんでした")
            continue
        (job / "asr").mkdir(exist_ok=True)
        write_json(job / "asr" / f"{index:03d}.words.json", [dataclasses.asdict(w) for w in words])
        spans = segment_words(words, cfg["minimum"], cfg["maximum"])
        bounds = acoustic_bounds(spans, audio, 48000)
        print("音声の無音区間を使って切り位置を調整しました。", flush=True)
        for span, (start, end) in zip(spans, bounds):
            clip_id = f"{index:03d}_{len(rows):05d}"
            # Durations are based on saved samples, not estimates from ASR.
            first, last = int(start * 48000), min(len(audio), int(end * 48000))
            sf.write(job / "clips" / f"{clip_id}.wav", audio[first:last], 48000, subtype="PCM_24")
            duration = (last - first) / 48000
            notes = [span.note] if span.note else []
            if duration < cfg["minimum"] or duration > cfg["maximum"]:
                notes.append("文脈優先・目安の秒数外")
            if span.confidence < 0.75:
                notes.append("文字起こし要確認")
            if duration > 30:
                notes.append("長い音声・VRAM使用量増加")
            rows.append(
                {
                    "use": True,
                    "id": clip_id,
                    "source": index,
                    "start": first / 48000,
                    "end": last / 48000,
                    "duration": duration,
                    "text": span.text,
                    "confidence": span.confidence,
                    "note": " / ".join(notes),
                }
            )
        print(f"分割完了: {len(spans)}クリップ", flush=True)
    if not rows:
        raise ValueError("学習に使用できる発話がありません。音声と言語設定を確認してください。")
    write_json(job / "rows.json", rows)
    write_json(job / "warnings.json", warnings)
    for warning in warnings:
        print("注意: " + warning, flush=True)


def encode(job):
    import soundfile as sf
    import torch
    from irodori_tts.codec import DACVAECodec

    cfg = read_json(job / "settings.json")
    is_v5 = cfg.get("model_variant", DEFAULT_MODEL) == V5_MODEL
    if is_v5:
        from irodori_tts.text_normalization import normalize_text

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPUが見つかりません。分割はCPUでも可能ですが学習にはCUDAが必要です。"
        )
    codec = DACVAECodec.load(device="cuda", normalize_db=-16.0)
    rows = [r for r in read_json(job / "rows.json") if r["use"]]
    if not rows:
        raise ValueError("学習対象が0件です。")
    temporary = job / "manifest.tmp"
    with temporary.open("w", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            audio, sr = sf.read(job / "clips" / (row["id"] + ".wav"), dtype="float32")
            with torch.inference_mode():
                latent = codec.encode_waveform(torch.from_numpy(audio).unsqueeze(0), sr)[0].cpu()
            if latent.ndim != 2 or latent.shape[1] != 32 or not torch.isfinite(latent).all():
                raise ValueError("不正なDACVAE潜在表現: " + row["id"])
            name = "latents/" + row["id"] + ".pt"
            torch.save(latent, job / name)
            record = {
                "text": row["text"],
                "latent_path": name,
                "num_frames": int(latent.shape[0]),
            }
            if is_v5:
                record["text"] = normalize_text(row["text"], preserve_tags=True).strip()
                if not record["text"]:
                    raise ValueError("文字起こしが空のクリップがあります: " + row["id"])
                if cfg.get("caption"):
                    record["style_captions"] = [cfg["caption"]]
            else:
                record["caption"] = cfg["caption"]
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"DACVAE変換 {i + 1}/{len(rows)} ({latent.shape[0]} frames)", flush=True)
    temporary.replace(job / "manifest.jsonl")


def train(job):
    import torch
    import yaml
    from huggingface_hub import snapshot_download
    from irodori_tts.config import ModelConfig
    from safetensors import safe_open

    cfg = read_json(job / "settings.json")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDAとBF16対応GPUが必要です。")
    variant = cfg.get("model_variant", DEFAULT_MODEL)
    profile = model_profile(variant)
    upstream = upstream_path(ROOT, variant)
    is_v5 = variant == V5_MODEL
    checkpoint = cfg.get("checkpoint", "").strip()
    if checkpoint:
        checkpoint = str(Path(checkpoint).expanduser().resolve())
        if not Path(checkpoint).is_file() or Path(checkpoint).suffix != ".safetensors":
            raise ValueError(f"{variant}の非量子化model.safetensorsを指定してください。")
    else:
        print(f"{variant}をダウンロードします（初回のみ・大容量）", flush=True)
        directory = snapshot_download(
            profile["repo"],
            allow_patterns=["*.json", "*.safetensors", "tokenizer/*", "*.model"],
        )
        checkpoint = str(Path(directory) / "model.safetensors")
    # Preserve the selected checkpoint's architecture, including its duration predictor.
    with safe_open(checkpoint, framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
    from irodori_tts.quantization import parse_quantization_metadata

    if parse_quantization_metadata(metadata) is not None:
        raise ValueError("量子化モデルは学習には使用できません。")
    raw_model_config = json.loads(metadata.get("config_json", "{}"))
    if ("prefix_dim" in raw_model_config) != is_v5:
        raise ValueError(f"指定モデルは{variant}の構成ではありません。学習モデルの選択とパスを確認してください。")
    if is_v5 and raw_model_config.get("flow_parameterization", "rf_velocity") != "rf_velocity":
        raise ValueError("v5-Smallの非量子化RF版model.safetensorsを指定してください。")
    valid_keys = {field.name for field in dataclasses.fields(ModelConfig)}
    from training_config import checkpoint_model, make_config

    model = checkpoint_model(metadata, valid_keys, variant)
    recipe = "train_v5_small_speaker_inversion.yaml" if is_v5 else "train_v4_small_speaker_inversion.yaml"
    defaults = yaml.safe_load((upstream / "configs" / recipe).read_text(encoding="utf-8"))
    records = [json.loads(line) for line in (job / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    if not records:
        raise ValueError("学習マニフェストが空です。")
    if is_v5:
        from irodori_tts.checkpoint import build_tokenizer, find_bundled_tokenizer

        tokenizer_dir = None
        if metadata.get("text_encoder_config_json"):
            tokenizer_dir = find_bundled_tokenizer(checkpoint, search_parent_dir=False)
        tokenizer = build_tokenizer(ModelConfig(**model), tokenizer_dir=tokenizer_dir)
    else:
        from irodori_tts.tokenizer import PretrainedTextTokenizer

        tokenizer = PretrainedTextTokenizer.from_pretrained(
            model["text_tokenizer_repo"],
            add_bos=model.get("text_add_bos", True),
            revision=model.get("text_encoder_revision"),
        )
    max_text = max(len(tokenizer.encode(r["text"])) for r in records)
    generated = make_config(
        metadata, valid_keys, defaults["train"], records, cfg, max_text, defaults.get("sampling")
    )
    embedding = None
    if cfg.get("initial_embedding"):
        embedding = Path(cfg["initial_embedding"]).expanduser().resolve()
        if not embedding.is_file():
            raise ValueError("追加学習用埋め込みファイルがありません。")
        with safe_open(embedding, framework="pt", device="cpu") as f:
            embedding_variant = (f.metadata() or {}).get("studio_model_variant")
        if embedding_variant and embedding_variant != variant:
            raise ValueError(f"指定した埋め込みは{embedding_variant}用です。{variant}で学習した埋め込みを指定してください。")
    output_dir = job / "output" / uuid.uuid4().hex[:12]
    output_dir.mkdir(parents=True)
    write_json(job / "training.json", {"output_dir": str(output_dir), "checkpoint": checkpoint,
                                      "model_variant": variant})
    run_config = job / profile["config_file"]
    run_config.write_text(yaml.safe_dump(generated, sort_keys=False), encoding="utf-8")
    write_json(
        job / "provenance.json",
        {
            "model_repo": profile["repo"],
            "model_variant": variant,
            "checkpoint": checkpoint,
            "upstream_commit": V5_UPSTREAM_COMMIT if is_v5 else "89f9d8fbd4d51ea019867ee1197725ede1df13c5",
            "samples": len(records),
            "settings": cfg,
        },
    )
    command = [
        sys.executable,
        "-u",
        str(upstream / "train.py"),
        "--config",
        str(run_config),
        "--manifest",
        str(job / "manifest.jsonl"),
        "--init-checkpoint",
        checkpoint,
        "--output-dir",
        str(output_dir),
        "--device",
        "cuda",
    ]
    if embedding is not None:
        command += ["--speaker-inversion-init-embedding", str(embedding)]
    print(
        "話者埋め込みのみ学習します。最長音声のframe数: " + str(max(r["num_frames"] for r in records)),
        flush=True,
    )
    setup_resume_environment(job, output_dir, command, checkpoint)
    launch_trainer(command)


def training_identity(job, checkpoint):
    import studio_state
    import torch

    from portability import training_config_path

    records = [
        json.loads(line)
        for line in (job / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    print("再開用に基盤モデルと素材の一致確認を行っています...", flush=True)
    training = read_json(job / "training.json")
    variant = training.get("model_variant", DEFAULT_MODEL)
    upstream = upstream_path(ROOT, variant)
    context = {
        "base_sha256": studio_state.digest(checkpoint),
        "manifest_sha256": studio_state.digest(job / "manifest.jsonl"),
        "latents": {r["latent_path"]: studio_state.digest(job / r["latent_path"]) for r in records},
        "rows_sha256": studio_state.digest(job / "rows.json"),
        "clips": {
            r["latent_path"]: studio_state.digest(
                job / "clips" / (Path(r["latent_path"]).stem + ".wav")
            )
            for r in records
        },
        "config_sha256": studio_state.digest(training_config_path(job, training)),
        "trainer_sha256": studio_state.digest(upstream / "train.py"),
        "extension_sha256": studio_state.digest(UPSTREAM / "studio_state.py"),
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
    }
    if variant == V5_MODEL:
        context["v5_bridge_sha256"] = studio_state.digest(ROOT / "v5_trainer.py")
        context["v5_loop_sha256"] = studio_state.digest(upstream / "irodori_tts/training/loop.py")
    return context


def setup_resume_environment(job, output_dir, command, checkpoint):
    context = training_identity(job, checkpoint)
    record = read_json(job / "training.json")
    if "--speaker-inversion-init-embedding" in command:
        from safetensors import safe_open

        embedding = command[command.index("--speaker-inversion-init-embedding") + 1]
        with safe_open(embedding, framework="pt", device="cpu") as f:
            expected_base = (f.metadata() or {}).get("studio_base_sha256")
        if expected_base and expected_base != context["base_sha256"]:
            raise ValueError("追加学習用の埋め込みと基盤モデルが一致しません。")
    from engine import project_name
    record.update(command=command, context=context, output_prefix=project_name(job) or "checkpoint")
    write_json(job / "training.json", record)
    os.environ["STUDIO_OUTPUT_PREFIX"] = record["output_prefix"]
    os.environ["STUDIO_STATE_DIR"] = str(output_dir)
    os.environ["STUDIO_PAUSE_FILE"] = str(job / "pause.request")
    os.environ["STUDIO_CONTEXT"] = json.dumps(context, sort_keys=True)
    os.environ.pop("STUDIO_RESUME_STATE", None)
    (job / "pause.request.complete").unlink(missing_ok=True)


def resume(job):
    from portability import output_path, resume_command, verify_context
    record = read_json(job / "training.json")
    variant = record.get("model_variant", DEFAULT_MODEL)
    output = output_path(job, record)
    state = output / "resume_state.pt"
    if not state.is_file() or "command" not in record:
        raise ValueError("再開用状態がありません。この機能の導入前の学習は完全再開できません。")
    request = read_json(job / "resume_request.json") if (job / "resume_request.json").exists() else {}
    checkpoint = request.get("checkpoint", "").strip() or record["checkpoint"]
    if not Path(checkpoint).is_file():
        if request.get("checkpoint", "").strip():
            raise ValueError("移行先モデルのパスが見つかりません。")
        from huggingface_hub import snapshot_download
        print(f"移行先で{variant}を取得します（キャッシュがあれば再利用）", flush=True)
        checkpoint = str(Path(snapshot_download(model_profile(variant)["repo"],
                        allow_patterns=["model.safetensors", "tokenizer/*"])) / "model.safetensors")
    context = training_identity(job, checkpoint)
    changed = verify_context(record, context, request.get("allow_environment_change", False))
    command = resume_command(record, job, checkpoint, ROOT, upstream_path(ROOT, variant), sys.executable)
    if "--speaker-inversion-init-embedding" in command:
        initial_index = command.index("--speaker-inversion-init-embedding") + 1
        initial = command[initial_index]
        asset = job / "assets/initial.speaker.safetensors"
        if asset.is_file():
            import torch
            payload = torch.load(state, map_location="cpu", weights_only=True)
            # Only the initialization path changes; optimizer/scheduler, tokens,
            # RNG, loader and immutable training identity remain untouched.
            if payload["train_config"]["speaker_inversion_init_embedding"] != str(asset):
                payload["train_config"]["speaker_inversion_init_embedding"] = str(asset)
                relocated = output / "resume_state_relocated.pt"
                temporary = output / "resume_state_relocated.tmp"
                torch.save(payload, temporary)
                temporary.replace(relocated)
                state = relocated
            command[initial_index] = str(asset)
        elif not Path(initial).is_file():
            raise ValueError("追加学習用の初期埋め込みが見つかりません。元PCと同じパスに配置してください。")
    if changed:
        print("移行先のGPU・CUDAで再開します。保存された学習状態は維持しますが、以降の数値結果は変わる場合があります。", flush=True)
    record.update(output_dir=str(output), checkpoint=checkpoint, command=command,
                  runtime_context=context)
    write_json(job / "training.json", record)
    (job / "pause.request.complete").unlink(missing_ok=True)
    os.environ["STUDIO_OUTPUT_PREFIX"] = record.get("output_prefix", "checkpoint")
    os.environ["STUDIO_STATE_DIR"] = record["output_dir"]
    os.environ["STUDIO_PAUSE_FILE"] = str(job / "pause.request")
    # The serialized state's original identity remains the immutable anchor.
    os.environ["STUDIO_CONTEXT"] = json.dumps(record["context"], sort_keys=True)
    os.environ["STUDIO_RESUME_STATE"] = str(state)
    launch_trainer(command)


def launch_trainer(command):
    command = list(command)
    upstream = UPSTREAM
    v5 = upstream_path(ROOT, V5_MODEL)
    if command[2] == str(v5 / "train.py"):
        command[2] = str(ROOT / "v5_trainer.py")
        upstream = v5
    elif command[2] == str(UPSTREAM / "train.py"):
        command[2] = str(ROOT / "named_trainer.py")
    if sys.platform == "win32":
        # os.execv on Windows can lose the parent relationship needed for taskkill /T.
        completed = subprocess.run(command, cwd=upstream, check=False)
        raise SystemExit(completed.returncode)
    os.chdir(upstream)
    os.execv(sys.executable, command)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["split", "encode", "train", "resume"])
    parser.add_argument("job")
    args = parser.parse_args()
    try:
        job = Path(args.job).resolve()
        if args.stage != "split":
            record = read_json(job / ("training.json" if args.stage == "resume" else "settings.json"))
            if record.get("model_variant", DEFAULT_MODEL) == V5_MODEL:
                sys.path.insert(0, str(upstream_path(ROOT, V5_MODEL)))
        globals()[args.stage](job)
    except Exception as error:
        from hf_access import access_failure_help
        help_text = access_failure_help(error)
        if help_text is None:
            raise
        print(help_text, flush=True)
        raise SystemExit(1) from None

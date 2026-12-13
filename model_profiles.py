"""Supported base models; missing selections in old projects mean Large."""

from pathlib import Path

DEFAULT_MODEL = "v4-Large"
V5_MODEL = "v5-Small"
V5_UPSTREAM_URL = "https://github.com/Aratako/Irodori-TTS.git"
V5_UPSTREAM_COMMIT = "2cb61fbec0594815809cb59ed01487b1c7157060"
MODEL_PROFILES = {
    "v4-Large": {
        "repo": "Aratako/Irodori-TTS-v4-Large",
        "model_dim": 2048,
        "num_layers": 24,
        "text_tokenizer_repo": "google/t5gemma-2-1b-1b",
        "config_file": "train_large_speaker.yaml",
    },
    "v4.1-Small": {
        "repo": "Aratako/Irodori-TTS-v4.1-Small",
        "model_dim": 1280,
        "num_layers": 12,
        "text_tokenizer_repo": "sbintuitions/modernbert-ja-310m",
        "config_file": "train_small_speaker.yaml",
    },
    V5_MODEL: {
        "repo": "Aratako/Irodori-TTS-v5-Small",
        "model_dim": 1280,
        "num_layers": 12,
        "text_tokenizer_repo": "sbintuitions/modernbert-ja-310m",
        "config_file": "train_v5_small_speaker.yaml",
    },
}


def upstream_path(root, variant):
    model_profile(variant)
    return root / ("irodori_v5" if variant == V5_MODEL else "irodori")


def model_profile(variant=DEFAULT_MODEL):
    if variant not in MODEL_PROFILES:
        raise ValueError("未対応の学習モデルです。学習モデルを選び直してください。")
    return MODEL_PROFILES[variant]


def cached_model(repo):
    """Read only this repository's snapshots, including older complete revisions."""
    from huggingface_hub import constants

    root = Path(constants.HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))
    try:
        current = (root / "refs/main").read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        current = ""
    snapshots = (root / "snapshots").glob("*")
    candidates = sorted((p for p in snapshots if p.is_dir()),
                        key=lambda p: (p.name == current, p.stat().st_mtime_ns), reverse=True)
    for directory in candidates:
        if complete_model(directory):
            return directory / "model.safetensors"
    return None


def complete_model(directory):
    files = ("model.safetensors", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json")
    return all((directory / name).is_file() and (directory / name).stat().st_size for name in files)


def resolve_model(variant, *, update=False):
    from huggingface_hub import HfApi, snapshot_download

    repo = model_profile(variant)["repo"]
    local = cached_model(repo)
    if local and not update:
        print(f"{variant} ローカルモデルを使用: {local}", flush=True)
        return local
    if update:
        # snapshot_download alone can silently return a stale cache when offline.
        latest = HfApi().model_info(repo).sha
        if local and local.parent.name == latest:
            return local
    print(f"{variant} 基盤モデルをダウンロード中（大容量）", flush=True)
    directory = Path(snapshot_download(repo, allow_patterns=["model.safetensors", "tokenizer/*"]))
    if update and directory.name != latest:
        raise RuntimeError("最新版を確認できませんでした。接続を確認して再試行してください。")
    if not complete_model(directory):
        raise RuntimeError("基盤モデルまたはトークナイザーの取得が不完全です。")
    return directory / "model.safetensors"

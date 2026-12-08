"""Supported base models; missing selections in old projects mean Large."""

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

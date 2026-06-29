MODELS = {
    "llama2_7b": {
        "hf_id": "meta-llama/Llama-2-7b-chat-hf",
        "layers": 32, "heads": 32, "dtype": "fp32",
        "fork": "v4.56.1",
        "datasets": {"ragtruth": "v0.2", "hallurag": "v0.1"},
    },
    "llama2_13b": {
        "hf_id": "meta-llama/Llama-2-13b-chat-hf",
        "layers": 40, "heads": 40, "dtype": "fp32",
        "fork": "v4.56.1",
        "hallurag_quants": ["int8", "float8", "int4"],
    },
    "mistral_7b_v01": {
        "hf_id": "mistralai/Mistral-7B-Instruct-v0.1",
        "layers": 32, "heads": 32, "dtype": "fp32",
        "fork": "v4.56.1",
    },
    "mistral_7b_v02": {
        "hf_id": "mistralai/Mistral-7B-Instruct-v0.2",
        "layers": 32, "heads": 32, "dtype": "fp32",
        "fork": "v4.56.1",
    },
    "llama3_8b": {
        "hf_id": "meta-llama/Meta-Llama-3-8B-Instruct",
        "layers": 32, "heads": 32, "dtype": "fp32",
        "fork": "v4.56.1",
        "protocol": "II",
    },
    "qwen3_8b": {
        "hf_id": "Qwen/Qwen3-8B",
        "layers": 36, "heads": 32, "dtype": "fp32",
        "fork": "v4.56.1",
    },
    "qwen35_9b": {
        "hf_id": "Qwen/Qwen3.5-9B",
        "layers": 32, "heads": 16, "dtype": "bf16",
        "fork": "v4.57.0.dev0",
        "full_attn_layers": [0, 4, 8, 12, 16, 20, 24, 28],
        "n_sources": 8,
    },
}

DEFAULT_HALLURAG_QUANTS = ["no-quant", "int8", "float8", "int4"]

RAGTRUTH_MODELS = ["llama2_7b", "llama2_13b", "mistral_7b_v02", "llama3_8b", "qwen3_8b", "qwen35_9b"]
HALLURAG_MODELS = ["llama2_7b", "llama2_13b", "mistral_7b_v01"]


def get_model_config(model_key):
    if model_key not in MODELS:
        raise ValueError(f"Unknown model key: {model_key}. Available: {list(MODELS.keys())}")
    return MODELS[model_key]


def get_hallurag_quants(model_key):
    cfg = get_model_config(model_key)
    return cfg.get("hallurag_quants", DEFAULT_HALLURAG_QUANTS)


def get_n_sources(model_key):
    cfg = get_model_config(model_key)
    return cfg.get("n_sources", 7)


def get_feature_dim_head(model_key):
    cfg = get_model_config(model_key)
    L, H = cfg["layers"], cfg["heads"]
    if model_key == "qwen35_9b":
        n_full = len(cfg["full_attn_layers"])
        return 4 * n_full * H + L + 2
    return 4 * L * H + L + 2


def get_feature_dim_pos(model_key):
    n = get_n_sources(model_key)
    return n * 18

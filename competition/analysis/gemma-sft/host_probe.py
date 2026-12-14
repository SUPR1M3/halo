# ruff: noqa: T201
"""Host cost of two per-step Python paths on Gemma 4 26B-A4B's module tree, built on the meta device: S2,
``base_transformers_model`` (accelerate's recursive unwrap walks every module), and S3, Halo's
``GradientCheckpointingLayer.__call__`` wrapper against the stock one with checkpointing off. Needs the model's config
in the HF cache (HF_HOME)."""

import time

import torch
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models import gradient_checkpointing
from halo.models.introspection.unwrapping import base_transformers_model

MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"


def per_call_us(fn, calls: int) -> float:
    fn()
    start = time.perf_counter()
    for _ in range(calls):
        fn()
    return (time.perf_counter() - start) / calls * 1e6


class _Layer(GradientCheckpointingLayer):
    def forward(self, hidden):
        return hidden


def main() -> None:
    config = AutoConfig.from_pretrained(MODEL, revision=REVISION)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    print(f"modules: {sum(1 for _ in model.modules())}")
    print(f"S2 base_transformers_model: {per_call_us(lambda: base_transformers_model(model), 50):.0f} us per call")

    layer, hidden = _Layer().train(), torch.zeros(1)
    patched = per_call_us(lambda: layer(hidden), 100_000)
    GradientCheckpointingLayer.__call__ = gradient_checkpointing._stock_layer_call
    stock = per_call_us(lambda: layer(hidden), 100_000)
    layers = len(config.get_text_config().layer_types)
    print(
        f"S3 layer call, checkpointing off: Halo's wrapper {patched:.2f} us, stock {stock:.2f} us; "
        f"{layers} layers: {(patched - stock) * layers:.1f} us per forward"
    )


if __name__ == "__main__":
    main()

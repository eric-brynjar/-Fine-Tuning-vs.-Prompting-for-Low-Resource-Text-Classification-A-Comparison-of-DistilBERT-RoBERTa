"""RoBERTa helpers: tokenizer load, sequence-classification vs MLM heads, SST-2 prompt template and verbalizer ids.

Padding and truncation are applied in ``train.py``, not here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from transformers import (
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)


ModelName = Literal["roberta-base"]
MethodName = Literal["fine_tune", "frozen", "prompt"]


@dataclass(frozen=True)
class ModelConfig:
    model_name: ModelName
    num_labels: int = 2
    max_length: int = 128


def build_tokenizer(config: ModelConfig) -> PreTrainedTokenizerBase:
    """Load the pretrained tokenizer. Max length and padding are applied in ``train.py``."""
    tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=True)
    return tokenizer


def build_sequence_model(config: ModelConfig, method: MethodName) -> PreTrainedModel:
    """Sequence classification head on RoBERTa; ``frozen`` trains only the head (encoder frozen)."""
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=config.num_labels,
    )

    if method == "frozen":
        for name, param in model.named_parameters():
            # RoBERTa head is named classifier or score depending on HF version.
            if "classifier" in name or "score" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

    return model


def build_roberta_config() -> ModelConfig:
    return ModelConfig(model_name="roberta-base")


def build_mlm_model(config: ModelConfig) -> AutoModelForMaskedLM:
    """MLM for prompt-based eval (compare logits at ``[MASK]`` for verbalizer tokens)."""
    return AutoModelForMaskedLM.from_pretrained(config.model_name)


def prompt_text(sentence: str, tokenizer: PreTrainedTokenizerBase) -> str:
    """Template: ``This movie was <mask>. <sentence>`` (mask token from the tokenizer)."""
    m = tokenizer.mask_token
    if m is None:
        raise ValueError("Tokenizer has no mask_token; cannot run prompt method.")
    return f"This movie was {m}. {sentence}"


def verbalizer_token_ids(
    tokenizer: PreTrainedTokenizerBase,
    positive_word: str = "great",
    negative_word: str = "terrible",
) -> tuple[int, int]:
    """First token id for each verbalizer (use first piece if the word is split)."""
    pos_ids = tokenizer.encode(positive_word, add_special_tokens=False)
    neg_ids = tokenizer.encode(negative_word, add_special_tokens=False)
    if not pos_ids or not neg_ids:
        raise ValueError(f"Could not encode verbalizer: {positive_word!r} / {negative_word!r}")
    return int(pos_ids[0]), int(neg_ids[0])


__all__ = [
    "ModelConfig",
    "ModelName",
    "MethodName",
    "build_tokenizer",
    "build_sequence_model",
    "build_mlm_model",
    "prompt_text",
    "verbalizer_token_ids",
    "build_roberta_config",
]


def main() -> None:
    cfg = build_roberta_config()
    tok = build_tokenizer(cfg)
    _ = build_sequence_model(cfg, "fine_tune")
    print("Loaded RoBERTa tokenizer vocab size:", len(tok))
    print("Loaded RoBERTa classification model for fine-tuning.")


if __name__ == "__main__":
    main()


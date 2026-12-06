"""Configuration for the TRL reference experiment."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    model: str = "Qwen/Qwen3-0.6B"
    dataset: str = "openai/gsm8k"
    seed: int = 42
    split_seed: int = 11868
    validation_size: int = 256
    train_limit: int = 64
    eval_limit: int = 16
    max_steps: int = 10
    num_generations: int = 4
    micro_batch_size: int = 2
    gradient_accumulation_steps: int = 2
    num_iterations: int = 2
    max_prompt_length: int = 1024
    max_completion_length: int = 256
    learning_rate: float = 5e-6
    beta: float = 0.04
    epsilon: float = 0.2
    temperature: float = 1.0
    lora_rank: int = 16
    lora_alpha: int = 32
    warmup_steps: int = 0
    save_steps: int = 10
    profile: bool = True
    profile_warmup_steps: int = 2
    device: str = "cuda"
    precision: str = "auto"
    attention_implementation: str = "sdpa"
    capture_failure: bool = False

    def validate(self):
        if type(self.capture_failure) is not bool:
            raise ValueError("capture_failure must be boolean")
        if self.device not in ("cuda", "cpu", "mps"):
            raise ValueError("device must be cuda, cpu, or mps")
        if self.precision not in ("auto", "fp32", "fp16", "bf16"):
            raise ValueError("precision must be auto, fp32, fp16, or bf16")
        if self.device != "cuda" and self.precision not in ("auto", "fp32"):
            raise ValueError("CPU/MPS reference runs support auto/fp32 only")
        if self.attention_implementation not in ("eager", "sdpa"):
            raise ValueError("attention_implementation must be eager or sdpa")
        for name in (
            "validation_size",
            "train_limit",
            "eval_limit",
            "max_steps",
            "num_generations",
            "micro_batch_size",
            "gradient_accumulation_steps",
            "num_iterations",
            "max_prompt_length",
            "max_completion_length",
            "lora_rank",
            "lora_alpha",
            "save_steps",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.num_generations < 2:
            raise ValueError("GRPO requires G >= 2")
        if self.effective_completion_batch % self.num_generations:
            raise ValueError(
                "micro_batch_size * gradient_accumulation_steps must be divisible by G"
            )
        if self.train_limit < self.prompt_batch_size:
            raise ValueError("Not enough training prompts for one generation batch")
        if self.eval_limit > self.validation_size:
            raise ValueError("eval_limit exceeds validation_size")
        if self.temperature != 1.0:
            raise ValueError(
                "Reference contract uses temperature=1, with no top-k/top-p filtering"
            )
        if not (self.learning_rate > 0 and self.beta >= 0 and 0 < self.epsilon < 1):
            raise ValueError(
                "Invalid learning rate, KL coefficient, or clipping threshold"
            )
        if self.profile_warmup_steps < 0 or self.warmup_steps < 0:
            raise ValueError("Warmup steps cannot be negative")
        return self

    @property
    def effective_completion_batch(self):
        return self.micro_batch_size * self.gradient_accumulation_steps

    @property
    def prompt_batch_size(self):
        return self.effective_completion_batch // self.num_generations


def load_config(path):
    return Config(**json.loads(Path(path).read_text(encoding="utf-8"))).validate()

"""Install LoRA patches via model.external_lib, after Ray assigns worker GPUs."""

from experiments.continual.lora_sdpo_train import install

install()

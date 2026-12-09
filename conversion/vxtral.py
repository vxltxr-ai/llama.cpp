from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Iterable, TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import ModelBase, gguf
from .llama import LlamaModel


def _is_vxtral_loopus(dir_model: Path) -> bool:
    cfg_path = dir_model / "config.json"
    if not cfg_path.is_file():
        return False
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    return cfg.get("model_type") == "vxtral" or "VxtralForCausalLM" in cfg.get("architectures", [])


@ModelBase.register_hparams_loader(_is_vxtral_loopus)
def _load_vxtral_loopus_hparams(dir_model: Path):
    cfg = json.loads((dir_model / "config.json").read_text(encoding="utf-8"))
    base_cfg = cfg.get("base_config_dict") or {}
    for k, v in base_cfg.items():
        cfg.setdefault(k, v)
    if "num_hidden_layers" not in cfg:
        total_layers = (
            len(cfg.get("encoder_layer_indices") or [])
            + len(cfg.get("reasoning_layer_indices") or [])
            + len(cfg.get("decoder_layer_indices") or [])
        )
        if total_layers > 0:
            cfg["num_hidden_layers"] = total_layers
    return cfg


@ModelBase.register("VxtralForCausalLM")
class VxtralLoopusModel(LlamaModel):
    model_arch = gguf.MODEL_ARCH.VXTRAL_LOOPUS

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        hp = self.hparams
        self.enc_layers = list(hp.get("encoder_layer_indices", []))
        self.reas_layers = list(hp.get("reasoning_layer_indices", []))
        self.dec_layers = list(hp.get("decoder_layer_indices", []))
        self.n_loops = int(hp.get("N", 4))
        self._gate_a_log: Tensor | None = None

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        if name == "encoder.embed_tokens.weight":
            return "model.embed_tokens.weight", gen
        if name == "decoder.norm.weight":
            return "model.norm.weight", gen
        if name == "decoder.lm_head.weight":
            return "lm_head.weight", gen

        # Маппим encoder.layers.{i}, reasoning.layers.{i}, decoder.layers.{i} в единый model.layers.{blk}
        m = re.match(r"^(encoder|reasoning|decoder)\.layers\.(\d+)\.(.+)$", name)
        if m:
            section, idx_str, rest = m.group(1), m.group(2), m.group(3)
            idx = int(idx_str)
            # Если чекпоинт уже хранит глобальный индекс (0..29), берём его, иначе смещаем по секциям
            if section == "encoder":
                blk = idx if idx >= 22 and False else idx
            elif section == "reasoning":
                blk = idx if idx >= 22 else 22 + idx
            else:
                blk = idx if idx >= 29 else 29 + idx
            return f"model.layers.{blk}.{rest}", gen

        return name, gen

    def _tensor_requires_f32(self, new_name: str, bid: int | None, n_dims: int) -> bool:
        if new_name.startswith(("reasoning.gate_", "reasoning.gate.", "q_head_")):
            return True
        return super()._tensor_requires_f32(new_name, bid, n_dims)

    def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int):
        if new_name.startswith("reasoning.gate.") or new_name.startswith("q_head_"):
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    def set_gguf_parameters(self):
        # Переключаем arch на vxtral_loopus до вызова базового set_gguf_parameters(),
        # который сам вызовет add_architecture() и запишет базовые ключи (включая rope.freq_base).
        self.gguf_writer.arch = "vxtral_loopus"
        super().set_gguf_parameters()

        arch = "vxtral_loopus"
        w = self.gguf_writer
        w.add_uint32(f"{arch}.encoder_layer_count", len(self.enc_layers))
        w.add_uint32(f"{arch}.reasoning_layer_count", len(self.reas_layers))
        w.add_uint32(f"{arch}.decoder_layer_count", len(self.dec_layers))
        w.add_uint32(f"{arch}.reasoning_steps", self.n_loops)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # SelectiveGate тензоры сохраняем в F32 без стандартной квантизации
        if name == "reasoning.gate.dt_input_proj.weight":
            dt_rank = int(data_torch.shape[0])
            self.gguf_writer.add_uint32("vxtral_loopus.reasoning.gate_dt_rank", dt_rank)
            yield ("reasoning.gate_dt_in.weight", data_torch.float())
            return
        if name == "reasoning.gate.A_log":
            neg_a = -torch.exp(data_torch.float())
            yield ("reasoning.gate_neg_a", neg_a)
            return
        if name == "reasoning.gate.delta_proj.weight":
            yield ("reasoning.gate_delta.weight", data_torch.float())
            return
        if name == "reasoning.gate.delta_proj.bias":
            yield ("reasoning.gate_delta.bias", data_torch.float())
            return

        # Голова оценки качества / ранней остановки q_head
        if name.startswith("q_head."):
            yield (name.replace(".", "_"), data_torch.float())
            return

        yield from super().modify_tensors(data_torch, name, bid)
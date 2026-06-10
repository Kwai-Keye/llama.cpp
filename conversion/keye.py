from __future__ import annotations

from typing import Any, Callable, Iterable, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import MmprojModel, ModelBase, TextModel, gguf, logger


@ModelBase.register("KeyeVL2MoeForConditionalGeneration")
class KeyeVL2MoeModel(TextModel):
    model_arch = gguf.MODEL_ARCH.KEYE_VL2

    def set_vocab(self):
        self._set_vocab_gpt2()

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        hparams = self.hparams

        mrope_section = hparams.get("rope_scaling", {}).get("mrope_section", None)
        if mrope_section is not None:
            self.gguf_writer.add_rope_dimension_count(2 * sum(mrope_section))
        else:
            self.gguf_writer.add_rope_dimension_count(hparams["head_dim"])

        moe_intermediate_size = hparams.get("moe_intermediate_size", 0)
        if moe_intermediate_size:
            self.gguf_writer.add_expert_feed_forward_length(moe_intermediate_size)

        self.gguf_writer.add_expert_shared_count(0)

        self.gguf_writer.add_expert_gating_func(
            gguf.ExpertGatingFuncType.SOFTMAX if hparams.get("expert_gating_func", "softmax") == "softmax"
            else gguf.ExpertGatingFuncType.SIGMOID)
        self.gguf_writer.add_expert_weights_norm(hparams.get("norm_topk_prob", True))

        self.gguf_writer.add_leading_dense_block_count(0)

        sa_config = hparams.get("sa_config", {})
        self.gguf_writer.add_indexer_head_count(sa_config.get("indexer_num_heads", 0))
        self.gguf_writer.add_indexer_key_length(sa_config.get("indexer_head_dim", 0))
        self.gguf_writer.add_indexer_top_k(sa_config.get("topk", 0))
        indexer_q_dim = sa_config.get("indexer_num_heads", 0) * sa_config.get("indexer_head_dim", 0)
        self.gguf_writer.add_indexer_q_dim(indexer_q_dim)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name.endswith("sa_indexer.q_proj.weight"):
            sa_config = self.hparams.get("sa_config", {})
            indexer_q_dim = sa_config.get("indexer_num_heads", 0) * sa_config.get("indexer_head_dim", 0)
            q_part = data_torch[:indexer_q_dim, :].contiguous()
            w_part = data_torch[indexer_q_dim:, :].contiguous()
            yield from super().modify_tensors(q_part, name.replace("sa_indexer.q_proj.weight", "sa_indexer.wq_b.weight"), bid)
            yield from super().modify_tensors(w_part, name.replace("sa_indexer.q_proj.weight", "sa_indexer.weights_proj.weight"), bid)
            return

        if name.endswith("sa_indexer.q_norm.weight"):
            yield from super().modify_tensors(data_torch, name, bid)
            return

        if name.endswith("mlp.experts.gate_up_proj") or name.endswith("mlp.experts.gate_up_proj.weight"):
            n_ff = data_torch.shape[-1] // 2
            gate = data_torch[..., :n_ff].transpose(1, 2).contiguous()
            up = data_torch[..., n_ff:].transpose(1, 2).contiguous()
            base_name = name
            if base_name.endswith(".weight"):
                base_name = base_name[:-len(".weight")]
            base_name = base_name[: -len(".gate_up_proj")] if ".gate_up_proj" in base_name else base_name
            yield from super().modify_tensors(gate, f"{base_name}.gate_proj.weight", bid)
            yield from super().modify_tensors(up, f"{base_name}.up_proj.weight", bid)
            return

        if name.endswith("mlp.experts.down_proj") or name.endswith("mlp.experts.down_proj.weight"):
            if data_torch.ndim == 3:
                data_torch = data_torch.transpose(1, 2).contiguous()
            if not name.endswith(".weight"):
                name = name + ".weight"
            yield from super().modify_tensors(data_torch, name, bid)
            return

        yield from super().modify_tensors(data_torch, name, bid)

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        if name.startswith("mlp_AR."):
            return None
        if "visual." in name or "vision." in name:
            return None
        return super().filter_tensors(item)


@ModelBase.register("KeyeVL2MoeForConditionalGeneration", "KeyeVL2VisionModel")
class KeyeVL2VisionModel(MmprojModel):
    model_arch = gguf.MODEL_ARCH.MMPROJ

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        self.gguf_writer.add_clip_projector_type(gguf.VisionProjectorType.KEYEVL2)

        vision_config = self.hparams.get("vision_config", {})
        self.gguf_writer.add_vision_spatial_merge_size(int(vision_config.get("spatial_merge_size", 2)))
        self.gguf_writer.add_vision_attention_layernorm_eps(vision_config.get("layer_norm_eps", 1e-6))
        self.gguf_writer.add_uint32("clip.vision.has_packing_position_embedding", 1)

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        if name.startswith("lm_head."):
            return None
        if name.startswith("model.embed_tokens."):
            return None
        if name.startswith("model.layers."):
            return None
        if name.startswith("model.norm."):
            return None
        if name.startswith("sa_indexer."):
            return None
        if "sa_indexer." in name:
            return None
        if name.startswith("visual.vision_model."):
            name = name.replace("visual.vision_model.", "v.", 1)
        if not name.startswith("v.") and not name.startswith("mlp_AR."):
            return None
        return super().filter_tensors((name, gen))

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        new_name = name
        if new_name.startswith("mlp_AR."):
            new_name = new_name.replace("mlp_AR.pre_norm.", "mm.input_norm.")
            new_name = new_name.replace("mlp_AR.linear_1.", "mm.0.")
            new_name = new_name.replace("mlp_AR.linear_2.", "mm.2.")
        elif new_name.startswith("v."):
            if "encoder.layers." in new_name:
                new_name = new_name.replace("v.encoder.layers.", "v.blk.")
                new_name = new_name.replace("layer_norm1.", "ln1.")
                new_name = new_name.replace("layer_norm2.", "ln2.")
                new_name = new_name.replace("self_attn.q_proj.", "attn_q.")
                new_name = new_name.replace("self_attn.k_proj.", "attn_k.")
                new_name = new_name.replace("self_attn.v_proj.", "attn_v.")
                new_name = new_name.replace("self_attn.out_proj.", "attn_out.")
                new_name = new_name.replace("mlp.fc1.", "ffn_up.")
                new_name = new_name.replace("mlp.fc2.", "ffn_down.")
            elif "embeddings.patch_embedding" in new_name:
                new_name = new_name.replace("v.embeddings.patch_embedding.", "v.patch_embd.")
            elif "embeddings.position_embedding" in new_name:
                new_name = new_name.replace("v.embeddings.position_embedding.", "v.position_embd.")
            elif "embeddings.packing_position_embedding" in new_name:
                new_name = new_name.replace("v.embeddings.packing_position_embedding.", "v.packing_position_embd.")
            elif "post_layernorm" in new_name:
                new_name = new_name.replace("v.post_layernorm.", "v.post_ln.")

        yield (new_name, data_torch)

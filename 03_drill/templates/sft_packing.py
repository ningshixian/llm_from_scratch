"""默写题: SFT Sequence Packing & 4D 块对角因果掩码
要求:
  1. pack_sequences 返回 (input_ids, position_ids, doc_ids)，每条文档 position 从 0 重置，pad 的 doc_id=0。
  2. build_packing_causal_mask(doc_ids) 返回 (B, 1, L, L) bool，禁止跨文档注意力，pad 行仅允许看对角线防 NaN。
"""
import torch


def pack_sequences(
    seqs: list[list[int]],
    max_len: int,
    pad_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raise NotImplementedError("TODO: greedy pack sequences with position_id reset")


def build_packing_causal_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError("TODO: construct 4D block-diagonal causal boolean mask")

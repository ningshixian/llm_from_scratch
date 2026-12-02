"""
Sequence Packing（4D 块对角因果掩码 + Position ID 重置）白板手撕

核心考点：
1. 为什么 Packing 后不能只用 is_causal=True？
   因为同一条序列里拼接了多段独立对话，若不隔离注意力，后面对话的 token 会看到前面对话的内容（cross-document leakage）。
2. RoPE 怎么处理？
   每遇到新文档，position_ids 必须从 0 重新计数，避免位置编码随拼接长度漂移。
"""

import torch
import torch.nn.functional as F


def pack_sequences(
    seqs: list[list[int]],
    max_len: int,
    pad_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """将多条变长序列贪心打包到固定长度 max_len，返回 (input_ids, position_ids, doc_ids)。"""
    input_ids = torch.full((max_len,), pad_id, dtype=torch.long)
    position_ids = torch.zeros((max_len,), dtype=torch.long)
    doc_ids = torch.zeros((max_len,), dtype=torch.long)  # 0 表示 pad，1..K 表示第 k 条文档

    cursor = 0
    for doc_idx, seq in enumerate(seqs, start=1):
        if cursor + len(seq) > max_len:
            break
        end = cursor + len(seq)
        input_ids[cursor:end] = torch.tensor(seq, dtype=torch.long)
        position_ids[cursor:end] = torch.arange(len(seq), dtype=torch.long)
        doc_ids[cursor:end] = doc_idx
        cursor = end
    return input_ids, position_ids, doc_ids


def build_packing_causal_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """
    构造 4D 块对角因果掩码 (B, 1, L, L)，True 表示允许关注：
    1) 非 pad（doc_id > 0）
    2) 同属一条文档（doc_i == doc_j）
    3) 满足因果关系（i >= j）
    """
    B, L = doc_ids.shape
    same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
    valid_q = (doc_ids > 0)[:, :, None]
    valid_k = (doc_ids > 0)[:, None, :]
    causal = torch.tril(torch.ones((L, L), dtype=torch.bool, device=doc_ids.device))[None, :, :]
    diag = torch.eye(L, dtype=torch.bool, device=doc_ids.device)[None, :, :]
    # pad 行只允许看自身对角位，防止整行 False 导致 softmax(-inf) 出现 NaN
    return ((same_doc & valid_q & valid_k & causal) | ((~valid_q) & diag)).unsqueeze(1)


if __name__ == "__main__":
    torch.manual_seed(0)
    ids, pos, docs = pack_sequences([[11, 12, 13], [21, 22]], max_len=7, pad_id=0)
    assert pos.tolist() == [0, 1, 2, 0, 1, 0, 0]
    assert docs.tolist() == [1, 1, 1, 2, 2, 0, 0]

    mask = build_packing_causal_mask(docs.unsqueeze(0))  # (1, 1, 7, 7)
    assert mask[0, 0, 3, 2].item() is False  # 文档 2 的 token 看不到文档 1
    assert mask[0, 0, 4, 3].item() is True   # 文档 2 内部因果可见

    # 验证修改文档 1 的隐状态，完全不影响文档 2 的注意力输出
    D = 8
    q = torch.randn(1, 1, 7, D)
    k = torch.randn(1, 1, 7, D)
    v = torch.randn(1, 1, 7, D)
    out1 = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    k_mod, v_mod = k.clone(), v.clone()
    k_mod[:, :, :3] += 10.0
    v_mod[:, :, :3] += 10.0
    out2 = F.scaled_dot_product_attention(q, k_mod, v_mod, attn_mask=mask)
    assert torch.allclose(out1[:, :, 3:5], out2[:, :, 3:5], atol=1e-6)
    print("packing 4D mask & position reset checks passed")

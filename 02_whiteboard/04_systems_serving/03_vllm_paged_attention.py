"""
vLLM PagedAttention 核心机制面试裸代码

覆盖高频考点：
1. 解决什么问题：消除按 max_len 连续预留带来的内部/外部显存碎片
2. 核心数据结构：
   - 物理块池 (Physical KV Pool): [num_blocks, block_size, num_kv_heads, head_dim]
   - 块表 (Block Table): 记录每个请求的 logical_block_idx -> physical_block_id 映射（物理块无需连续）
   - 空闲块管理器 (Free Block Allocator): Prefill 按需 ceil(L / block_size) 分配，Decode 仅跨块边界时申请 1 块
3. Paged Attention 计算：按 block_table 逐块读取 K/V 计算 Attention（结合 Online Softmax 或按页聚合）
"""

import math
import torch
import torch.nn.functional as F


class RequestState:
    def __init__(self, request_id: int, prompt_len: int):
        self.request_id = request_id
        self.seq_len = prompt_len
        self.block_table: list[int] = []


class PagedKVCacheManager:
    """用物理块池 + 逻辑块表模拟 vLLM 的 KV Cache 分页管理与按页读取。"""

    def __init__(self, num_blocks: int, block_size: int, num_kv_heads: int, head_dim: int):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim

        # 物理显存池: [num_blocks, block_size, num_kv_heads, head_dim]
        self.k_pool = torch.zeros(num_blocks, block_size, num_kv_heads, head_dim)
        self.v_pool = torch.zeros(num_blocks, block_size, num_kv_heads, head_dim)
        self.free_blocks: list[int] = list(range(num_blocks))

    def allocate_for_prefill(self, req: RequestState, k: torch.Tensor, v: torch.Tensor) -> None:
        """Prefill 阶段按 ceil(prompt_len / block_size) 分配物理块并写入 KV。"""
        assert not req.block_table and k.shape == v.shape
        prompt_len = k.size(0)
        needed = math.ceil(prompt_len / self.block_size)
        if len(self.free_blocks) < needed:
            raise RuntimeError("OOM: 空闲物理块不足")

        allocated = self.free_blocks[:needed]
        del self.free_blocks[:needed]
        req.block_table.extend(allocated)
        req.seq_len = prompt_len

        for pos in range(prompt_len):
            blk_id = req.block_table[pos // self.block_size]
            slot = pos % self.block_size
            self.k_pool[blk_id, slot] = k[pos]
            self.v_pool[blk_id, slot] = v[pos]

    def append_for_decode(self, req: RequestState, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        """Decode 阶段追加 1 个新 token 的 KV；仅当旧尾块已满时申请新物理块。"""
        new_pos = req.seq_len
        if new_pos % self.block_size == 0:
            if not self.free_blocks:
                raise RuntimeError("OOM: Decode 扩容物理块不足")
            req.block_table.append(self.free_blocks.pop(0))

        blk_id = req.block_table[new_pos // self.block_size]
        slot = new_pos % self.block_size
        self.k_pool[blk_id, slot] = k_new
        self.v_pool[blk_id, slot] = v_new
        req.seq_len += 1

    def release(self, req: RequestState) -> None:
        """释放请求占用的所有物理块。"""
        self.free_blocks.extend(req.block_table)
        self.free_blocks.sort()
        req.block_table.clear()
        req.seq_len = 0

    def paged_attention_decode(self, req: RequestState, q: torch.Tensor) -> torch.Tensor:
        """单步 Decode 时按块表非连续物理块计算 Attention: q 形状 [num_kv_heads, head_dim]。"""
        scale = 1.0 / math.sqrt(self.head_dim)
        # 按逻辑块表顺序索引物理块，截断至实际 seq_len（注意不能对物理块号排序）
        k_blocks = self.k_pool[req.block_table].reshape(-1, self.num_kv_heads, self.head_dim)[:req.seq_len]
        v_blocks = self.v_pool[req.block_table].reshape(-1, self.num_kv_heads, self.head_dim)[:req.seq_len]

        # k_blocks, v_blocks: [S, H, d] -> [H, S, d]
        k_h = k_blocks.transpose(0, 1)
        v_h = v_blocks.transpose(0, 1)
        scores = torch.einsum("hd,hsd->hs", q, k_h) * scale
        probs = F.softmax(scores, dim=-1)
        return torch.einsum("hs,hsd->hd", probs, v_h)


if __name__ == "__main__":
    torch.manual_seed(42)
    mgr = PagedKVCacheManager(num_blocks=6, block_size=4, num_kv_heads=2, head_dim=8)

    # 先分配并释放一个请求，制造非连续物理块序号
    req_tmp = RequestState(0, 4)
    mgr.allocate_for_prefill(req_tmp, torch.randn(4, 2, 8), torch.randn(4, 2, 8))

    req = RequestState(1, 5)
    k_prompt, v_prompt = torch.randn(5, 2, 8), torch.randn(5, 2, 8)
    mgr.allocate_for_prefill(req, k_prompt, v_prompt)
    mgr.release(req_tmp)  # 释放 block 0

    # Decode 追加到第 9 个 token，触发跨块扩容（使用刚释放的 block 0 -> block_table 为 [1, 2, 0]）
    k_extra, v_extra = torch.randn(4, 2, 8), torch.randn(4, 2, 8)
    for t in range(4):
        mgr.append_for_decode(req, k_extra[t], v_extra[t])
    assert req.block_table == [1, 2, 0] and req.seq_len == 9

    # 验证非连续块表计算的 PagedAttention 与连续 K/V 参考完全一致
    q_cur = torch.randn(2, 8)
    out_paged = mgr.paged_attention_decode(req, q_cur)

    k_full = torch.cat([k_prompt, k_extra], dim=0).transpose(0, 1)
    v_full = torch.cat([v_prompt, v_extra], dim=0).transpose(0, 1)
    out_ref = (F.softmax((q_cur.unsqueeze(1) @ k_full.transpose(-2, -1)) / math.sqrt(8), dim=-1) @ v_full).squeeze(1)
    assert torch.allclose(out_paged, out_ref, atol=1e-6)
    print("all PagedAttention checks passed")

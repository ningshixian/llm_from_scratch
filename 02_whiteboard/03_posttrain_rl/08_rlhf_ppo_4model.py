import torch
import torch.nn as nn
import torch.nn.functional as F

r"""
================================================================================
模块名称: RLHF-PPO 核心算法实现 (LLM-PPO Alignment Engine)
================================================================================

一、架构概览 (4-Model Setup):
    - Actor (策略模型): 待微调的生成模型，在更新阶段持续优化。
    - Reference Model (基座参考): 参数严格冻结的 SFT 模型，用于计算 KL 散度，防止策略退化。
    - Reward Model (奖励模型): 参数冻结的判别/打分模型，针对完整生成的对话质量输出全局标量得分。
    - Critic (价值模型): 与 Actor 架构同等规模但输出标量的估值网络，为生成的每个 Token 预测状态价值 V(s_t)。

二、Token 级奖励重构 & Loss:
    1. Token-level Reward Shaping:
       R_t = - \beta * D_KL(\pi_\theta || \pi_{ref}) + \delta(t == T) * r_\psi(x, y)
       采用单样本对数比率 (Log-Ratio) 估计逐步散度，终端处累加 RM 标量评分。
    2. GAE 边界阻断:
       \delta_t = R_t + \gamma * V(s_{t+1}) * M_{t+1} - V(s_t)
       \hat{A}_t = \sum_{l=0}^\infty (\gamma \lambda)^l \delta_{t+l}
       包含边界严格阻断逻辑，防止越过 <eos> 的伪价值倒灌。
    3. PPO-Clip Policy Loss & Value Loss:
       - Actor Loss 施加重要度采样比率剪裁 (clip_eps)，限制单步更新幅度。
       - Critic Loss 施加价值剪裁 (vf_clip_eps)，提升价值估计稳定性。

三、掩码边界处理
为了解决 LLM 变长文本生成与强化学习时序决策的割裂，模块显式区分并协同三层掩码:
    1. Padding Mask (M_pad, [B, L]): 
       标记物理内存中的有效字符与批处理 PAD 占位符。
    2. Attention Mask (M_attn, [B, 1, L, L]): 
       模型内部将 M_pad 与单向下三角因果矩阵求交集，防止未来信息与 PAD 泄露。
    3. Dynamic Generation Mask (自己来):
       严格限定动作优化空间。通过 cumsum 动态扫描首次出现的 <eos> 位置：
       Prompt 区域置 0，首个 <eos> 之后的所有 PAD 步置 0，仅保留有效的 Action Token。

四、关键数值稳定性设计:
    - Masked Whitening: 优势归一化
    仅在 M_gen == 1 的有效动作步上统计均值与方差，
    避免 PAD 的全零张量稀释方差或偏移基线。
    - Token-Weighted Averaging: 最终 Actor/Critic Loss 的分母严格除以真实有效动作数
    (\sum M_gen)，确保梯度大小与变长批次的实际信息量严格对齐。
"""

class RLHF_PPO:
    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module,
        ref_model: nn.Module,
        reward_model: nn.Module,
        eos_token_id: int,               # 补充: 动态判定终止符
        pad_token_id: int = 0,
        kl_coef: float = 0.05,
        clip_eps: float = 0.2,
        vf_clip_eps: float = 0.2,
        gamma: float = 1.0,
        lam: float = 0.95,
        lr: float = 1e-4,
    ):
        self.actor = actor
        self.critic = critic
        self.ref_model = ref_model.eval()        # 冻结参数
        self.reward_model = reward_model.eval()  # 冻结参数

        self.eos_token_id = eos_token_id  # 用于动态生成掩码
        self.pad_token_id = pad_token_id
        self.kl_coef = kl_coef          # KL 散度惩罚系数 (beta)
        self.clip_eps = clip_eps        # 截断阈值
        self.vf_clip_eps = vf_clip_eps  # 价值函数剪裁阈值
        self.gamma = gamma              # 折扣因子
        self.lam = lam                  # GAE 平滑因子
        self.optimizer_actor = torch.optim.AdamW(self.actor.parameters(), lr=lr)
        self.optimizer_critic = torch.optim.AdamW(self.critic.parameters(), lr=lr)
    
    def build_dynamic_gen_mask(self, gen_tokens: torch.Tensor) -> torch.Tensor:
        """
        动态构建 gen_mask:
        保留首个 <eos> 及其之前的所有 Token，首个 <eos> 之后的所有填充步全部置 0。
        gen_tokens 形状: (B, gen_len)
        """
        is_eos = (gen_tokens == self.eos_token_id)
        eos_cumsum = torch.cumsum(is_eos, dim=-1)
        gen_mask = (eos_cumsum == 0) | (is_eos & (eos_cumsum == 1))
        # 排除可能已经存在的 pad_token
        is_not_pad = (gen_tokens != self.pad_token_id)
        gen_mask = gen_mask & is_not_pad
        return gen_mask.float()

    @torch.no_grad()
    def compute_rewards_with_kl(
        self,
        seq_tokens: torch.Tensor,       # shape: (B, L)
        attention_mask: torch.Tensor,   # shape: (B, L)
        prompt_len: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L = seq_tokens.shape
        gen_tokens = seq_tokens[:, prompt_len:]    # (B, gen_len)
        
        # 1. 动态生成 gen_mask：遇到 <eos> 即刻截断
        gen_mask = self.build_dynamic_gen_mask(gen_tokens)  # (B, gen_len)

        # 2. 获取 Actor 与 Ref 模型的 logits 与 log_probs
        actor_logits = self.actor(seq_tokens, attention_mask=attention_mask).logits[:, prompt_len - 1 : -1, :]
        ref_logits = self.ref_model(seq_tokens, attention_mask=attention_mask).logits[:, prompt_len - 1 : -1, :]

        actor_log_probs = actor_logits.log_softmax(dim=-1).gather(2, gen_tokens.unsqueeze(-1)).squeeze(-1)
        ref_log_probs = ref_logits.log_softmax(dim=-1).gather(2, gen_tokens.unsqueeze(-1)).squeeze(-1)

        # 3. Token-level KL 惩罚: log(pi / ref)
        kl = actor_log_probs - ref_log_probs
        rewards = -self.kl_coef * kl

        # 4. 注入 Reward Model 标量奖励 到最后一个生成 token
        rm_score = self.reward_model(seq_tokens, attention_mask=attention_mask)   # (B,)
        
        # 找到每个 batch 中最后一个有效 token 的索引 (即首个 <eos> 或达到最大长度处)
        last_indices = (gen_mask.sum(dim=-1).long() - 1).clamp_min(0)
        for b in range(B):
            rewards[b, last_indices[b]] += rm_score[b]

        # 严格屏蔽有效范围外的奖励
        rewards = rewards * gen_mask
        return rewards, actor_log_probs, gen_mask

    def compute_token_gae(
        self,
        rewards: torch.Tensor,      # (B, gen_len)
        values: torch.Tensor,       # (B, gen_len)
        gen_mask: torch.Tensor      # (B, gen_len)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """针对 Token 序列计算反向 GAE"""
        B, T = rewards.shape
        advantages = torch.zeros_like(rewards)  # 优势估计数组
        last_gae = torch.zeros(B, device=rewards.device)  # 初始化 GAE 累计值为 0

        for t in reversed(range(T)):    # 从后往前计算
            # 若下一步存在，仅在下一步也是有效动作时保留价值预测，否则阻断为 0
            if t == T - 1:
                next_val = torch.zeros(B, device=rewards.device)
            else:
                next_val = values[:, t + 1] * gen_mask[:, t + 1]
            
            # 1. 仅在有效动作步计算单步 TD-Error
            delta = (rewards[:, t] + self.gamma * next_val - values[:, t]) * gen_mask[:, t]
            
            # 2. 关键阻断: 若当前步无效(已过EOS)，递归累计的 last_gae 必须清零，绝不向前传递
            last_gae = (delta + self.gamma * self.lam * last_gae) * gen_mask[:, t]
            advantages[:, t] = last_gae

        returns = advantages + values
        return advantages, returns  # 优势 回报

    @staticmethod
    def masked_whiten(advantages: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """仅对有效 Token 区域进行标准化（总体方差）"""
        mask_sum = mask.sum()
        if mask_sum == 0:
            return advantages
        mean = (advantages * mask).sum() / mask_sum
        var = (((advantages - mean) ** 2) * mask).sum() / mask_sum
        std = torch.sqrt(var + eps)
        return ((advantages - mean) / std) * mask

    def loss_step(
        self,
        seq_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
        prompt_len: int,
        old_log_probs: torch.Tensor,  # (B, gen_len)
        old_values: torch.Tensor,     # (B, gen_len)
        advantages: torch.Tensor,     # (B, gen_len)
        returns: torch.Tensor,        # (B, gen_len)
        gen_mask: torch.Tensor        # (B, gen_len)
    ) -> dict:
        """计算 Actor 和 Critic 的损失"""
        self.actor.train()
        self.critic.train()
        gen_tokens = seq_tokens[:, prompt_len:]

        # 1. 重新前向推理,获得当前 Actor log_prob 与 Critic value（与 Actor 对齐到 prompt_len-1:-1，即 V(s_t)）
        new_logits = self.actor(seq_tokens, attention_mask=attention_mask).logits[:, prompt_len - 1 : -1, :]
        new_log_probs = new_logits.log_softmax(dim=-1).gather(2, gen_tokens.unsqueeze(-1)).squeeze(-1)
        new_values = self.critic(seq_tokens, attention_mask=attention_mask)[:, prompt_len - 1 : -1]
        
        # 2. 对优势进行 Masked Whiten 标准化
        norm_advantages = self.masked_whiten(advantages, gen_mask)

        # 3. Actor Loss (PPO-Clip)
        ratio = torch.exp(new_log_probs - old_log_probs)
        surr1 = ratio * norm_advantages
        surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * norm_advantages
        actor_loss = -torch.min(surr1, surr2)
        actor_loss = (actor_loss * gen_mask).sum() / (gen_mask.sum() + 1e-8)
        # Masking (关键：只计算 Response 部分的 Loss)
        
        # 3. Critic Loss (Value Clip)
        value_pred_clipped = old_values + torch.clamp(
            new_values - old_values, -self.vf_clip_eps, self.vf_clip_eps
        )
        vf_loss1 = (new_values - returns) ** 2
        vf_loss2 = (value_pred_clipped - returns) ** 2
        critic_loss = 0.5 * torch.max(vf_loss1, vf_loss2)
        critic_loss = (critic_loss * gen_mask).sum() / (gen_mask.sum() + 1e-8)

        # 4. 反向传播更新
        self.optimizer_actor.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
        self.optimizer_actor.step()

        self.optimizer_critic.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
        self.optimizer_critic.step()

        return {
            "actor_loss": actor_loss.item(),
            "critic_loss": critic_loss.item(),
        }


if __name__ == "__main__":
    from types import SimpleNamespace

    torch.manual_seed(42)
    device = torch.device("cpu")
    VOCAB, HIDDEN = 64, 16
    EOS_ID, PAD_ID = 2, 0
    PROMPT_LEN, GEN_LEN = 4, 6
    ROLLOUT_BATCH_SIZE, MINI_BATCH_SIZE, PPO_EPOCHS = 8, 4, 2

    class _ToyActor(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(VOCAB, HIDDEN)
            self.head = nn.Linear(HIDDEN, VOCAB)

        def forward(self, ids, attention_mask=None):
            return SimpleNamespace(logits=self.head(self.emb(ids)))

        def generate(self, prompts, max_new_tokens):
            gen = torch.randint(3, VOCAB, (prompts.size(0), max_new_tokens), device=prompts.device)
            return torch.cat([prompts, gen], dim=1)

    class _ToyCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(VOCAB, HIDDEN)
            self.head = nn.Linear(HIDDEN, 1)

        def forward(self, ids, attention_mask=None):
            return self.head(self.emb(ids)).squeeze(-1)

    class _ToyRM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(VOCAB, HIDDEN)
            self.head = nn.Linear(HIDDEN, 1)

        def forward(self, ids, attention_mask=None):
            return self.head(self.emb(ids[:, -1])).squeeze(-1)

    actor, ref_model = _ToyActor().to(device), _ToyActor().to(device)
    critic, reward_model = _ToyCritic().to(device), _ToyRM().to(device)

    rlhf = RLHF_PPO(
        actor=actor,
        critic=critic,
        ref_model=ref_model,
        reward_model=reward_model,
        eos_token_id=EOS_ID,
        pad_token_id=PAD_ID,
    )

    with torch.no_grad():
        prompts = torch.randint(3, VOCAB, (ROLLOUT_BATCH_SIZE, PROMPT_LEN), device=device)
        seq_tokens = rlhf.actor.generate(prompts, max_new_tokens=GEN_LEN)
        attention_mask = torch.ones_like(seq_tokens)
        # Critic V(s_t) 严格对齐 Actor 预测 gen_tokens 的位置 prompt_len - 1 : -1
        old_values = rlhf.critic(seq_tokens, attention_mask=attention_mask)[:, PROMPT_LEN - 1 : -1]
        rewards, old_log_probs, gen_mask = rlhf.compute_rewards_with_kl(
            seq_tokens, attention_mask, PROMPT_LEN
        )
        advantages, returns = rlhf.compute_token_gae(rewards, old_values, gen_mask)
    
    # =========================================================================
    # 阶段 2: PPO Mini-Batch 多轮更新
    # =========================================================================
    num_samples = ROLLOUT_BATCH_SIZE
    
    for epoch in range(PPO_EPOCHS):
        # 打乱样本索引
        perm = torch.randperm(num_samples, device=device)
        
        for start_idx in range(0, num_samples, MINI_BATCH_SIZE):
            batch_idx = perm[start_idx : start_idx + MINI_BATCH_SIZE]
            
            # 切出当前 Mini-Batch
            metrics = rlhf.loss_step(
                seq_tokens=seq_tokens[batch_idx],
                attention_mask=attention_mask[batch_idx],
                prompt_len=PROMPT_LEN,
                old_log_probs=old_log_probs[batch_idx],
                old_values=old_values[batch_idx],
                advantages=advantages[batch_idx],
                returns=returns[batch_idx],
                gen_mask=gen_mask[batch_idx]
            )

        print(f"Epoch {epoch + 1}/{PPO_EPOCHS} 完成 | "
              f"Actor Loss: {metrics['actor_loss']:.4f} | "
              f"Critic Loss: {metrics['critic_loss']:.4f}")
    
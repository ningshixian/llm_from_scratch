import torch
import torch.nn as nn
import torch.nn.functional as F

"""
在 InstructGPT / RLHF 场景中，MDP 的状态是 Prompt + 历史上已生成的 Tokens，动作是自回归预测下一个 Token。
相比传统连续/离散控制 PPO，核心架构演进与关键工程细节如下：

1. 四模型协同 (Colocated 4-Model Pipeline)：
   - Actor (策略模型): 待微调的生成模型，在更新阶段持续优化。
   - Reference Model (基座参考): 参数严格冻结的 SFT 模型，用于计算 KL 散度，防止策略退化。
   - Reward Model (奖励模型): 参数冻结的判别/打分模型，针对完整生成的对话质量输出全局标量得分。
   - Critic (价值模型): 与 Actor 架构同等规模但输出标量的估值网络，为生成的每个 Token 预测状态价值 V(s_t)。

2. Token 级奖励重构
   - Token 级别 KL 惩罚: 中间生成步仅接受 -β * (log π_actor - log π_ref)，约束每一步的生成漂移。
   - 终点奖励注入: RM 的全局标量分数仅在有效回复的最后一个有效 Token (通常为首个 <eos> 处) 叠加，避免早期步骤产生虚假的先验信用分配。

3. 掩码工程机制 (Masking Strategy)：
   - 动态生成掩码 (Dynamic Gen Mask): 
     因自回归提前终止机制，模型可能在 max_new_tokens 到达前输出 <eos>。
     必须通过 cumsum 等算子追踪首个 <eos> 位置，保留 <eos> 自身（负责学习终止停机能力），将 <eos> 之后的所有填充步严格置 0。
   - 注意力掩码修正 (Attention Mask Correction):
     将动态生成的 Gen Mask 同步更新至全局 Attention Mask，防止 RM 和后续前向计算受到 Response 内部 Padding 噪声的注意污染。
   - 梯度与损失归一化 (Valid Token-Weighted Loss):
     剔除 Prompt 区域与终止后的无效 Padding，计算 Policy Loss 与 Value Loss 时仅以当前 Batch 内的有效 Token 总数 (sum(gen_mask)) 作为分母，避免长短句不一导致的梯度过度稀释。

4. 优势估计与优化细节 (Advantage & Policy Update)：
   - GAE 边界阻断:
     反向累加 GAE 时，必须以下一步是否为有效 Token (next_non_terminal = gen_mask[:, t+1]) 进行截断，防止已结束样本越界自举下一时刻的非零价值。
   - 掩码感知的优势归一化 (Masked Advantage Normalization):
     优势值仅在 gen_mask == 1 的有效 Token 集合上统计均值与方差，避免被大量 Padding 0 拉偏基准分布。
   - 两阶段分离与更新策略:
     Rollout 阶段在 no_grad 下执行采样与基线评估；随后在大 Batch 内部切分 Mini-batch，执行极少量 Epoch (通常 1~2 轮) 的 PPO-Clip 迭代，平衡样本利用率与分布稳定性。
"""

class RLHF_PPO:
    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module,
        ref_model: nn.Module,
        reward_model: nn.Module,
        eos_token_id: int,               # 补充: 动态判定终止符
        kl_coef: float = 0.05,
        clip_eps: float = 0.2,
        vf_clip_eps: float = 0.2,
        gamma: float = 1.0,
        lam: float = 0.95
    ):
        self.actor = actor
        self.critic = critic
        self.ref_model = ref_model.eval()        # 冻结参数
        self.reward_model = reward_model.eval()  # 冻结参数

        self.eos_token_id = eos_token_id  # 用于动态生成掩码
        self.kl_coef = kl_coef          # KL 散度惩罚系数 (beta)
        self.clip_eps = clip_eps        # 截断阈值
        self.vf_clip_eps = vf_clip_eps  # 价值函数损失权重
        self.gamma = gamma              # 折扣因子
        self.lam = lam                  # GAE 平滑因子
    
    def build_dynamic_gen_mask(self, gen_tokens: torch.Tensor) -> torch.Tensor:
        """
        动态构建 gen_mask:
        保留首个 <eos> 及其之前的所有 Token，首个 <eos> 之后的所有填充步全部置 0。
        gen_tokens 形状: (B, gen_len)
        """
        is_eos = (gen_tokens == self.eos_token_id)
        eos_cumsum = torch.cumsum(is_eos, dim=-1)
        # 还没遇到 eos (cumsum == 0) 或 正好是首个 eos (is_eos=True 且 cumsum==1)
        gen_mask = (eos_cumsum == 0) | (is_eos & (eos_cumsum == 1))
        return gen_mask.float()

    @torch.no_grad()
    def compute_rewards_with_kl(
        self,
        seq_tokens: torch.Tensor,       # shape: (B, L)
        attention_mask: torch.Tensor,   # shape: (B, L)
        prompt_len: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        计算每个 token 的 KL 惩罚，并在最后一个有效 token 上注入 Reward 标量
        """
        B, L = seq_tokens.shape
        gen_tokens = seq_tokens[:, prompt_len:]    # (B, gen_len)
        
        # 1. 动态生成 gen_mask：遇到 <eos> 即刻截断
        gen_mask = self.build_dynamic_gen_mask(gen_tokens)  # (B, gen_len)

        # 2. 获取 Actor 与 Ref 模型的 logits 与 log_probs
        actor_logits = self.actor(seq_tokens).logits[:, prompt_len - 1 : -1, :]
        ref_logits = self.ref_model(seq_tokens).logits[:, prompt_len - 1 : -1, :]

        actor_log_probs = actor_logits.log_softmax(dim=-1).gather(2, gen_tokens.unsqueeze(-1)).squeeze(-1)
        ref_log_probs = ref_logits.log_softmax(dim=-1).gather(2, gen_tokens.unsqueeze(-1)).squeeze(-1)

        # 3. Token-level KL 惩罚: log(pi / ref)
        kl = actor_log_probs - ref_log_probs
        rewards = -self.kl_coef * kl

        # 4. 注入 Reward Model 标量奖励 到最后一个生成 token
        # RM 给出针对整个序列的标量评分 (B,)
        rm_score = self.reward_model(seq_tokens, attention_mask=attention_mask)
        
        # 找到每个 batch 中最后一个有效 token 的索引 (即首个 <eos> 或达到最大长度处)
        last_indices = gen_mask.sum(dim=-1).long() - 1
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
        gae = 0                                 # 初始化 GAE 累计值为 0

        for t in reversed(range(T)):    # 从后往前计算
            next_value = values[:, t + 1] if t + 1 < T else 0.0
            # TD Error (时序差分误差): (真实奖励 + 对未来的折现预测) - 当前预测
            delta = rewards[:, t] + self.gamma * next_value - values[:, t]
            gae = delta + self.gamma * self.lam * gae
            advantages[:, t] = gae * gen_mask[:, t]

        returns = advantages + values
        return advantages, returns  # 优势 回报

    def loss_step(
        self,
        seq_tokens: torch.Tensor,
        prompt_len: int,
        old_log_probs: torch.Tensor,  # (B, gen_len)
        old_values: torch.Tensor,     # (B, gen_len)
        advantages: torch.Tensor,     # (B, gen_len)
        returns: torch.Tensor,        # (B, gen_len)
        gen_mask: torch.Tensor        # (B, gen_len)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """计算 Actor 和 Critic 的损失"""
        self.actor.train()
        self.critic.train()
        gen_tokens = seq_tokens[:, prompt_len:]

        # 1. 重新前向推理,获得当前 Actor log_prob 与 Critic value
        new_logits = self.actor(seq_tokens).logits[:, prompt_len - 1 : -1, :]
        new_log_probs = new_logits.log_softmax(dim=-1).gather(2, gen_tokens.unsqueeze(-1)).squeeze(-1)
        new_values = self.critic(seq_tokens)[:, prompt_len:]

        # 2. Actor Loss (PPO-Clip)
        ratio = torch.exp(new_log_probs - old_log_probs)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages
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
    
    # 模拟环境与配置参数
    EOS_ID = 2
    PROMPT_LEN = 8
    GEN_LEN = 16
    ROLLOUT_BATCH_SIZE = 128   # 一次 Rollout 采样的 Prompt 数量
    MINI_BATCH_SIZE = 32      # PPO 单步反向传播的批大小
    PPO_EPOCHS = 2            # 对这批经验重复更新 2 轮
    
    # 初始化四模型
    rlhf = RLHF_PPO(
        actor=actor,
        critic=critic,
        ref_model=ref_model,
        reward_model=reward_model,
        eos_token_id=EOS_ID
    )
    
    # =========================================================================
    # 阶段 1: Rollout 采样 (全量在 torch.no_grad 下进行)
    # =========================================================================
    with torch.no_grad():
        # 1. 模拟采样 Prompt，并自回归生成 Response
        prompts = torch.randint(3, 256, (ROLLOUT_BATCH_SIZE, PROMPT_LEN), device=device)
        seq_tokens = rlhf.actor.generate(prompts, max_new_tokens=GEN_LEN)  # (B, L)
        attention_mask = torch.ones_like(seq_tokens)

        # 2. 获取基线值估算 (Critic)
        old_values = rlhf.critic(seq_tokens)[:, PROMPT_LEN:]  # (B, gen_len)

        # 3. 动态算 Mask、KL 惩罚与 RM 注入
        rewards, old_log_probs, gen_mask = rlhf.compute_rewards_with_kl(
            seq_tokens, attention_mask, PROMPT_LEN
        )

        # 4. 全局计算 Token-level GAE 优势与目标回报
        advantages, returns = rlhf.compute_token_gae(rewards, old_values, gen_mask)
        
        # 保存轨迹 trajectories
        trajectories = {
            'input_ids': prompts,
            'seq_tokens': seq_tokens,
            'old_log_probs': old_log_probs, # [B, L]
            'rewards': rewards,             # [B, L]
            'values': old_values,           # [B, L]
            'advantages': advantages,     # [B, L]
            'returns': returns,               # [B, L]
            'attention_mask': attention_mask,
            'loss_mask': gen_mask
        }
    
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
    
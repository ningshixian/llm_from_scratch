import torch
import torch.nn as nn
import torch.nn.functional as F

"""
在 InstructGPT / RLHF 场景中，状态是 prompt + generated tokens，动作是生成下一个 token。
核心差异在于：

1. 四个模型协同：
- Actor（待训练生成模型）
- Ref Model（冻结的 SFT 基座，用于计算 KL 散度）
- Critic（价值模型，每个 token 预测一个标量 value）
- Reward Model（奖励模型，针对完整回复给出标量打分）

2. KL 惩罚调整奖励：
- 非最后一个 token 仅接受 KL 惩罚，最后一个 token 额外叠加 RM 奖励。

3. 工程细节：
计算 Loss 时必须 Mask 掉 Prompt 和 Padding（只优化生成的 Response），
且在更新循环中重新计算 Log Probs & Value
"""

class RLHF_PPO:
    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module,
        ref_model: nn.Module,
        reward_model: nn.Module,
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

        self.kl_coef = kl_coef          # KL 散度惩罚系数 (beta)
        self.clip_eps = clip_eps        # 截断阈值
        self.vf_clip_eps = vf_clip_eps  # 价值函数损失权重
        self.gamma = gamma              # 折扣因子
        self.lam = lam                  # GAE 平滑因子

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
        gen_mask = attention_mask[:, prompt_len:]  # (B, gen_len)
        gen_tokens = seq_tokens[:, prompt_len:]    # (B, gen_len)

        # 1. 获取 Actor 与 Ref 模型的 logits
        actor_logits = self.actor(seq_tokens).logits[:, prompt_len - 1 : -1, :]
        ref_logits = self.ref_model(seq_tokens).logits[:, prompt_len - 1 : -1, :]

        actor_log_probs = actor_logits.log_softmax(dim=-1).gather(2, gen_tokens.unsqueeze(-1)).squeeze(-1)
        ref_log_probs = ref_logits.log_softmax(dim=-1).gather(2, gen_tokens.unsqueeze(-1)).squeeze(-1)

        # 2. Token-level KL 惩罚: log(pi / ref)
        kl = actor_log_probs - ref_log_probs
        rewards = -self.kl_coef * kl

        # 3. 注入 Reward Model 标量奖励 到最后一个生成 token
        # RM 给出针对整个序列的标量评分 (B,)
        rm_score = self.reward_model(seq_tokens, attention_mask=attention_mask)
        
        # 找到每个 batch 中最后一个有效 token 的索引
        last_indices = gen_mask.sum(dim=-1).long() - 1
        for b in range(B):
            rewards[b, last_indices[b]] += rm_score[b]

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
        gen_tokens = seq_tokens[:, prompt_len:]

        # 1. 重新前向获得当前 Actor log_prob 与 Critic value
        new_logits = self.actor(seq_tokens).logits[:, prompt_len - 1 : -1, :]
        new_log_probs = new_logits.log_softmax(dim=-1).gather(2, gen_tokens.unsqueeze(-1)).squeeze(-1)
        new_values = self.critic(seq_tokens)[:, prompt_len:]

        # 2. Actor Loss (PPO-Clip)
        ratio = torch.exp(new_log_probs - old_log_probs)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages
        actor_loss = -torch.min(surr1, surr2)
        actor_loss = (actor_loss * gen_mask).sum() / gen_mask.sum()
        # Masking (关键：只计算 Response 部分的 Loss)
        
        # 3. Critic Loss (Value Clip)
        value_pred_clipped = old_values + torch.clamp(
            new_values - old_values, -self.vf_clip_eps, self.vf_clip_eps
        )
        vf_loss1 = (new_values - returns) ** 2
        vf_loss2 = (value_pred_clipped - returns) ** 2
        critic_loss = 0.5 * torch.max(vf_loss1, vf_loss2)
        critic_loss = (critic_loss * gen_mask).sum() / gen_mask.sum()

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
    rlhf = RLHF_PPO()
    MAX_STEPS = 20
    PPO_EPOCHS = 2  # RLHF 中通常极小
    MINI_BATCH_SIZE = 64
    
    # 初始化四模型
    
    for step in range(MAX_STEPS):
        # 阶段 1: Rollout 采样
        trajectories = collect_trajectories(prompt)
        
        # 阶段 2: 计算优势和回报
        rewards, _, gen_mask = rlhf.compute_rewards_with_kl(trajectories)
        advantages, returns = rlhf.compute_token_gae(rewards, values, gen_mask)
        
        # 阶段3. PPO 更新循环 (同一批数据,多轮 Epoch 更新 Actor 与 Critic)
        for epoch in range(PPO_EPOCHS):
            for traj in trajectories:   
                # 对当前这个 mini-batch 执行 1 次更新
                rlhf.loss_step(traj, advantages, returns)


    # def collect_trajectories(self, train_data):
    #     """阶段 1: 采样 (Rollout) - 获取经验数据"""
    #     trajectories = []

    #     for batch in DataLoader(train_data, batch_size=MINI_BATCH_SIZE):
    #         prompts = batch['input_ids']
    #         with torch.no_grad():
    #             # 1. Actor 生成 (Rollout)，包括 Prompt + Response
    #             seq_ids = self.actor_model.generate(prompts)  # [batch, seq_len]
    #             # 标记哪些是 Response (1), 哪些是 Prompt/Padding (0)
    #             action_mask = (seq_ids != 0).long() 

    #             # 2. 获取 actor/ref 的log概率
    #             logits = self.actor_model(seq_ids)
    #             old_log_probs = F.log_softmax(logits, dim=-1)
    #             ref_logits = self.ref_model(seq_ids)
    #             ref_log_probs = F.log_softmax(ref_logits, dim=-1)

    #             # 3. 获取价值估计 (Value)
    #             old_values = self.critic_model(seq_ids).squeeze(-1)
            
    #             # 4. 计算奖励 (Reward + KL Penalty)
    #             # 原始奖励 (Scalar) → 只在最后一个 token 有值，前面都是 0
    #             raw_rewards = self.reward_model(seq_ids)    #[batch, 1] 的标量
    #             # KL 惩罚 (Per Token) → 将 KL 惩罚应用到每一步的奖励中
    #             kl_penalty = self.kl_beta * (old_log_probs - ref_log_probs)
    #             rewards = -kl_penalty
    #             last_idxs = action_mask.sum(dim=1) - 1
    #             rewards[:, last_idxs] += raw_rewards.view(-1)

    #             # 修正：Mask 掉 Prompt 部分的奖励和 KL，防止干扰
    #             rewards = rewards * action_mask 
            
    #         # 存储轨迹
    #         trajectories.append({
    #             'input_ids': prompts,
    #             'seq_ids': seq_ids,
    #             'old_log_probs': old_log_probs, # [B, L]
    #             'rewards': rewards,             # [B, L]
    #             'values': old_values,           # [B, L]
    #             'masks': action_mask            # [B, L]
    #         })
            
    #     return trajectories
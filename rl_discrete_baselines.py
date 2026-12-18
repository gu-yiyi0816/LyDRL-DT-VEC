import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
import random


def _to_tensor(arr, device):
    return torch.as_tensor(arr, dtype=torch.float32, device=device)


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=(128, 128)):
        super().__init__()
        layers = []
        prev = in_dim
        for width in hidden:
            layers += [nn.Linear(prev, width), nn.ReLU()]
            prev = width
        layers += [nn.Linear(prev, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class PPODiscreteAgent:
    def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99, gae_lambda=0.95,
                 clip_eps=0.2, entropy_coef=0.01, value_coef=0.5,
                 update_interval=256, update_epochs=4, minibatch_size=128, device='cpu'):
        self.device = torch.device(device)
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.update_interval = update_interval
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size

        self.actor = MLP(state_dim, action_dim).to(self.device)
        self.critic = MLP(state_dim, 1).to(self.device)
        self.optim = torch.optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()), lr=lr)

        self.buffer = []
        self.loss_history = []
        self.value_loss_history = []

    def select_action(self, state, deterministic=False):
        state_t = _to_tensor(state, self.device).unsqueeze(0)
        logits = self.actor(state_t)
        dist = torch.distributions.Categorical(logits=logits)
        if deterministic:
            action = torch.argmax(logits, dim=-1)
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        value = self.critic(state_t).squeeze(-1)
        return int(action.item()), float(log_prob.item()), float(value.item())

    def store(self, state, action, log_prob, value, reward, done):
        self.buffer.append((np.array(state, dtype=np.float32), action, log_prob, value, reward, done))

    def _compute_gae(self, rewards, values, dones):
        values = np.append(values, 0.0)
        advantages = np.zeros_like(rewards, dtype=np.float32)
        gae = 0.0
        for idx in reversed(range(len(rewards))):
            delta = rewards[idx] + self.gamma * values[idx + 1] * (1.0 - dones[idx]) - values[idx]
            gae = delta + self.gamma * self.gae_lambda * (1.0 - dones[idx]) * gae
            advantages[idx] = gae
        returns = advantages + values[:-1]
        return advantages, returns

    def update_if_needed(self, force=False):
        if (not force) and len(self.buffer) < self.update_interval:
            return
        if len(self.buffer) == 0:
            return

        states = np.array([x[0] for x in self.buffer], dtype=np.float32)
        actions = np.array([x[1] for x in self.buffer], dtype=np.int64)
        old_log_probs = np.array([x[2] for x in self.buffer], dtype=np.float32)
        values = np.array([x[3] for x in self.buffer], dtype=np.float32)
        rewards = np.array([x[4] for x in self.buffer], dtype=np.float32)
        dones = np.array([1.0 if x[5] else 0.0 for x in self.buffer], dtype=np.float32)

        advantages, returns = self._compute_gae(rewards, values, dones)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        states_t = _to_tensor(states, self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        old_log_probs_t = _to_tensor(old_log_probs, self.device)
        adv_t = _to_tensor(advantages, self.device)
        ret_t = _to_tensor(returns, self.device)

        n = states_t.size(0)
        idxs = np.arange(n)
        last_policy_loss = 0.0
        last_value_loss = 0.0

        for _ in range(self.update_epochs):
            np.random.shuffle(idxs)
            for start in range(0, n, self.minibatch_size):
                mb_idx = idxs[start:start + self.minibatch_size]
                mb_states = states_t[mb_idx]
                mb_actions = actions_t[mb_idx]
                mb_old_logp = old_log_probs_t[mb_idx]
                mb_adv = adv_t[mb_idx]
                mb_ret = ret_t[mb_idx]

                logits = self.actor(mb_states)
                dist = torch.distributions.Categorical(logits=logits)
                new_logp = dist.log_prob(mb_actions)
                entropy = dist.entropy().mean()
                ratio = torch.exp(new_logp - mb_old_logp)

                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                value_pred = self.critic(mb_states).squeeze(-1)
                value_loss = F.mse_loss(value_pred, mb_ret)

                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
                self.optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()), 1.0)
                self.optim.step()

                last_policy_loss = float(policy_loss.item())
                last_value_loss = float(value_loss.item())

        self.loss_history.append(last_policy_loss)
        self.value_loss_history.append(last_value_loss)
        self.buffer.clear()


class SACDiscreteAgent:
    def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99, tau=0.01,
                 alpha=0.2, batch_size=128, replay_size=50000, update_interval=1, device='cpu'):
        self.device = torch.device(device)
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha
        self.batch_size = batch_size
        self.update_interval = update_interval

        self.policy = MLP(state_dim, action_dim).to(self.device)
        self.q1 = MLP(state_dim, action_dim).to(self.device)
        self.q2 = MLP(state_dim, action_dim).to(self.device)
        self.target_q1 = MLP(state_dim, action_dim).to(self.device)
        self.target_q2 = MLP(state_dim, action_dim).to(self.device)
        self.target_q1.load_state_dict(self.q1.state_dict())
        self.target_q2.load_state_dict(self.q2.state_dict())

        self.policy_optim = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.q_optim = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)

        self.replay = deque(maxlen=replay_size)
        self.loss_history = []
        self.value_loss_history = []
        self.step_count = 0

    def select_action(self, state, deterministic=False):
        state_t = _to_tensor(state, self.device).unsqueeze(0)
        logits = self.policy(state_t)
        probs = F.softmax(logits, dim=-1)
        if deterministic:
            action = torch.argmax(probs, dim=-1)
            logp = torch.log(torch.gather(probs, 1, action.unsqueeze(-1)).clamp(min=1e-8)).squeeze(-1)
        else:
            dist = torch.distributions.Categorical(probs=probs)
            action = dist.sample()
            logp = dist.log_prob(action)
        return int(action.item()), float(logp.item())

    def store(self, state, action, reward, next_state, done):
        self.replay.append((np.array(state, dtype=np.float32), action, float(reward), np.array(next_state, dtype=np.float32), float(done)))

    def _soft_update(self, target, src):
        for target_param, src_param in zip(target.parameters(), src.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - self.tau) + src_param.data * self.tau)

    def update_if_needed(self):
        self.step_count += 1
        if len(self.replay) == 0:
            return
        if self.step_count % self.update_interval != 0:
            return

        effective_batch_size = min(len(self.replay), self.batch_size)
        batch = random.sample(self.replay, effective_batch_size)
        states = _to_tensor(np.stack([x[0] for x in batch]), self.device)
        actions = torch.as_tensor([x[1] for x in batch], dtype=torch.long, device=self.device)
        rewards = _to_tensor(np.array([x[2] for x in batch], dtype=np.float32), self.device)
        next_states = _to_tensor(np.stack([x[3] for x in batch]), self.device)
        dones = _to_tensor(np.array([x[4] for x in batch], dtype=np.float32), self.device)

        with torch.no_grad():
            next_logits = self.policy(next_states)
            next_probs = F.softmax(next_logits, dim=-1)
            next_log_probs = torch.log(next_probs.clamp(min=1e-8))
            target_q1 = self.target_q1(next_states)
            target_q2 = self.target_q2(next_states)
            min_target_q = torch.min(target_q1, target_q2)
            v_next = torch.sum(next_probs * (min_target_q - self.alpha * next_log_probs), dim=-1)
            target = rewards + self.gamma * (1.0 - dones) * v_next

        q1_vals = self.q1(states).gather(1, actions.unsqueeze(-1)).squeeze(-1)
        q2_vals = self.q2(states).gather(1, actions.unsqueeze(-1)).squeeze(-1)
        q_loss = F.mse_loss(q1_vals, target) + F.mse_loss(q2_vals, target)

        self.q_optim.zero_grad()
        q_loss.backward()
        nn.utils.clip_grad_norm_(list(self.q1.parameters()) + list(self.q2.parameters()), 1.0)
        self.q_optim.step()

        logits = self.policy(states)
        probs = F.softmax(logits, dim=-1)
        log_probs = torch.log(probs.clamp(min=1e-8))
        q1_pi = self.q1(states)
        q2_pi = self.q2(states)
        min_q_pi = torch.min(q1_pi, q2_pi)
        policy_loss = torch.sum(probs * (self.alpha * log_probs - min_q_pi), dim=-1).mean()

        self.policy_optim.zero_grad()
        policy_loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.policy_optim.step()

        self._soft_update(self.target_q1, self.q1)
        self._soft_update(self.target_q2, self.q2)

        self.loss_history.append(float(policy_loss.item()))
        self.value_loss_history.append(float(q_loss.item()))


class DDPGDiscreteAgent:
    """
    DDPG adapted for discrete action spaces.

    Architecture
    ------------
    * Actor  : state  ->  score vector (action_dim,)
               Action selected via argmax(scores + Gaussian noise) during training.
    * Critic : state  ->  Q(s, a) for all a  (action_dim,)
               Avoids one-hot embedding; directly comparable to SAC Discrete.

    Training
    --------
    * Critic: DQN-style Bellman backup with target networks.
    * Actor : maximise E_a[Q(s,a)] via differentiable soft-argmax
              (weighted sum over softmax probabilities).
    * Soft target-network updates (Polyak averaging, tau).
    * Gaussian exploration noise with exponential decay.
    """

    def __init__(self, state_dim, action_dim,
                 lr_actor=1e-4, lr_critic=3e-4,
                 gamma=0.99, tau=0.005,
                 batch_size=128, replay_size=50000,
                 noise_std=0.3, noise_decay=0.9995, min_noise=0.02,
                 update_interval=1, device='cpu'):
        self.device      = torch.device(device)
        self.action_dim  = action_dim
        self.gamma       = gamma
        self.tau         = tau
        self.batch_size  = batch_size
        self.update_interval = update_interval
        self.noise_std   = noise_std
        self.noise_decay = noise_decay
        self.min_noise   = min_noise

        # Networks
        self.actor         = MLP(state_dim, action_dim).to(self.device)
        self.target_actor  = MLP(state_dim, action_dim).to(self.device)
        self.critic        = MLP(state_dim, action_dim).to(self.device)
        self.target_critic = MLP(state_dim, action_dim).to(self.device)

        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())

        self.actor_optim  = torch.optim.Adam(self.actor.parameters(),  lr=lr_actor)
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=lr_critic)

        self.replay = deque(maxlen=replay_size)

        self.loss_history       = []   # actor loss per update  -> saved as cost_his
        self.value_loss_history = []   # critic loss per update -> saved as test_cost_his
        self.step_count = 0

    # ------------------------------------------------------------------ #
    def select_action(self, state, deterministic=False):
        """Return discrete action index."""
        state_t = _to_tensor(state, self.device).unsqueeze(0)
        with torch.no_grad():
            scores = self.actor(state_t).squeeze(0).cpu().numpy()
        if not deterministic:
            noise = np.random.normal(0.0, self.noise_std, size=scores.shape)
            scores = scores + noise
            self.noise_std = max(self.min_noise, self.noise_std * self.noise_decay)
        return int(np.argmax(scores))

    def store(self, state, action, reward, next_state, done):
        self.replay.append((
            np.array(state,      dtype=np.float32),
            int(action),
            float(reward),
            np.array(next_state, dtype=np.float32),
            float(done),
        ))

    def _soft_update(self, target, src):
        for tp, sp in zip(target.parameters(), src.parameters()):
            tp.data.copy_(tp.data * (1.0 - self.tau) + sp.data * self.tau)

    def update_if_needed(self):
        self.step_count += 1
        if len(self.replay) == 0:
            return
        if self.step_count % self.update_interval != 0:
            return

        effective_batch_size = min(len(self.replay), self.batch_size)
        batch        = random.sample(self.replay, effective_batch_size)
        states       = _to_tensor(np.stack([x[0] for x in batch]), self.device)
        actions      = torch.as_tensor([x[1] for x in batch], dtype=torch.long, device=self.device)
        rewards      = _to_tensor(np.array([x[2] for x in batch], dtype=np.float32), self.device)
        next_states  = _to_tensor(np.stack([x[3] for x in batch]), self.device)
        dones        = _to_tensor(np.array([x[4] for x in batch], dtype=np.float32), self.device)

        # ── Critic update (Bellman) ──────────────────────────────────────
        with torch.no_grad():
            next_scores  = self.target_actor(next_states)          # (B, A)
            next_actions = next_scores.argmax(dim=-1)              # (B,)
            next_q       = self.target_critic(next_states).gather(
                               1, next_actions.unsqueeze(-1)).squeeze(-1)
            target_q = rewards + self.gamma * (1.0 - dones) * next_q

        current_q   = self.critic(states).gather(1, actions.unsqueeze(-1)).squeeze(-1)
        critic_loss = F.mse_loss(current_q, target_q)

        self.critic_optim.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optim.step()

        # ── Actor update (maximise expected Q via soft-argmax) ───────────
        actor_scores = self.actor(states)                          # (B, A)
        actor_probs  = F.softmax(actor_scores, dim=-1)             # differentiable
        with torch.no_grad():
            q_vals = self.critic(states)                           # (B, A)  detach critic
        actor_loss = -(actor_probs * q_vals).sum(dim=-1).mean()

        self.actor_optim.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optim.step()

        # ── Soft target update ───────────────────────────────────────────
        self._soft_update(self.target_actor,  self.actor)
        self._soft_update(self.target_critic, self.critic)

        self.loss_history.append(float(actor_loss.item()))
        self.value_loss_history.append(float(critic_loss.item()))

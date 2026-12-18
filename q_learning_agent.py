import pickle
from collections import defaultdict, deque

import numpy as np


class QLearning:
    def __init__(
        self,
        state_dim,
        action_space,
        learning_rate=0.001,
        discount_factor=0.95,
        exploration_rate=1.0,
        exploration_decay=0.9995,
        min_exploration_rate=0.05,
        lr_decay=0.9999,
        min_learning_rate=1e-4,
        training_interval=20,
        batch_size=64,
        memory_size=1024,
        target_update_freq=100,
        use_target_network=False,
        gradient_clip=1.0,
        reward_scale=1.0,
        prioritized_replay=False,
        state_quantization=0.1,
    ):
        self.state_dim = int(state_dim)
        self.action_space = np.asarray(action_space)
        self.n_actions = len(self.action_space)

        self.learning_rate = float(learning_rate)
        self.discount_factor = float(discount_factor)
        self.exploration_rate = float(exploration_rate)
        self.exploration_decay = float(exploration_decay)
        self.min_exploration_rate = float(min_exploration_rate)
        self.lr_decay = float(lr_decay)
        self.min_learning_rate = float(min_learning_rate)

        self.training_interval = int(training_interval)
        self.batch_size = int(batch_size)
        self.memory_size = int(memory_size)
        self.target_update_freq = int(target_update_freq)
        self.use_target_network = bool(use_target_network)
        self.gradient_clip = float(gradient_clip)
        self.reward_scale = float(reward_scale)
        self.prioritized_replay = bool(prioritized_replay)

        self.state_quantization = float(state_quantization)

        self.q_table = defaultdict(lambda: np.zeros(self.n_actions, dtype=np.float32))
        self.target_q_table = defaultdict(lambda: np.zeros(self.n_actions, dtype=np.float32))

        self.memory = deque(maxlen=self.memory_size)
        self.memory_counter = 0
        self.step_counter = 0

        self.cost_his = []
        self.test_cost_his = []
        self.rewards_history = []
        self.avg_reward = 0.0

    def _state_to_key(self, state):
        state_arr = np.asarray(state, dtype=np.float32).reshape(-1)
        if self.state_quantization > 0:
            quantized = np.round(state_arr / self.state_quantization) * self.state_quantization
        else:
            quantized = state_arr
        return tuple(np.round(quantized, 3).tolist())

    def _get_q_values(self, state_key, use_target=False):
        if use_target and self.use_target_network:
            return self.target_q_table[state_key]
        return self.q_table[state_key]

    def select_action(self, state, deterministic=False):
        state_key = self._state_to_key(state)

        if deterministic:
            q_values = self._get_q_values(state_key)
            action_idx = int(np.argmax(q_values))
        else:
            if np.random.rand() < self.exploration_rate:
                action_idx = np.random.randint(self.n_actions)
            else:
                q_values = self._get_q_values(state_key)
                action_idx = int(np.argmax(q_values))

        return action_idx, self.action_space[action_idx]

    def learn(self, state, action_idx, reward, next_state):
        state_key = self._state_to_key(state)
        next_state_key = self._state_to_key(next_state)

        reward = float(reward) * self.reward_scale
        action_idx = int(action_idx)

        current_q = self.q_table[state_key][action_idx]
        next_q_max = float(np.max(self._get_q_values(next_state_key, use_target=True)))
        td_target = reward + self.discount_factor * next_q_max
        td_error = td_target - current_q

        self.q_table[state_key][action_idx] = current_q + self.learning_rate * td_error

        self.memory.append((state_key, action_idx, reward, next_state_key, abs(td_error)))
        self.memory_counter = min(self.memory_counter + 1, self.memory_size)

        self.rewards_history.append(reward)
        if self.rewards_history:
            self.avg_reward = float(np.mean(self.rewards_history[-1000:]))

        self.step_counter += 1

        if self.step_counter % self.training_interval == 0:
            self.cost_his.append(float(abs(td_error)))

        if self.step_counter % (self.training_interval * 5) == 0:
            if self.cost_his:
                self.test_cost_his.append(float(np.mean(self.cost_his[-max(1, self.training_interval // 2):])))
            else:
                self.test_cost_his.append(float(abs(td_error)))

        if self.use_target_network and self.step_counter % self.target_update_freq == 0:
            self._sync_target_network()

        self.exploration_rate = max(self.min_exploration_rate, self.exploration_rate * self.exploration_decay)
        self.learning_rate = max(self.min_learning_rate, self.learning_rate * self.lr_decay)

    def _sync_target_network(self):
        for key, values in self.q_table.items():
            self.target_q_table[key] = values.copy()

    def get_status_report(self):
        return {
            'states_count': len(self.q_table),
            'exploration_rate': float(self.exploration_rate),
            'learning_rate': float(self.learning_rate),
            'avg_reward': float(self.avg_reward),
            'memory_size': int(self.memory_size),
            'memory_counter': int(self.memory_counter),
        }

    def save_q_table(self, filepath):
        data = {
            'q_table': dict(self.q_table),
            'target_q_table': dict(self.target_q_table),
            'exploration_rate': self.exploration_rate,
            'learning_rate': self.learning_rate,
            'step_counter': self.step_counter,
            'cost_his': self.cost_his,
            'test_cost_his': self.test_cost_his,
            'rewards_history': self.rewards_history,
            'avg_reward': self.avg_reward,
            'state_quantization': self.state_quantization,
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)

    def load_q_table(self, filepath):
        with open(filepath, 'rb') as f:
            data = pickle.load(f)

        loaded_q = data.get('q_table', {})
        self.q_table = defaultdict(lambda: np.zeros(self.n_actions, dtype=np.float32))
        for key, values in loaded_q.items():
            self.q_table[key] = np.asarray(values, dtype=np.float32)

        loaded_target_q = data.get('target_q_table', {})
        self.target_q_table = defaultdict(lambda: np.zeros(self.n_actions, dtype=np.float32))
        for key, values in loaded_target_q.items():
            self.target_q_table[key] = np.asarray(values, dtype=np.float32)

        self.exploration_rate = float(data.get('exploration_rate', self.exploration_rate))
        self.learning_rate = float(data.get('learning_rate', self.learning_rate))
        self.step_counter = int(data.get('step_counter', 0))
        self.cost_his = list(data.get('cost_his', []))
        self.test_cost_his = list(data.get('test_cost_his', []))
        self.rewards_history = list(data.get('rewards_history', []))
        self.avg_reward = float(data.get('avg_reward', 0.0))
        self.state_quantization = float(data.get('state_quantization', self.state_quantization))
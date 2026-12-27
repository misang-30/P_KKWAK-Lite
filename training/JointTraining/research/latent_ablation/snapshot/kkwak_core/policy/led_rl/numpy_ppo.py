from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from .encoding import OBSERVATION_SIZE
from .env import LEDGridEnv
from .numpy_nn import Adam, MLP, save_npz


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=-1, keepdims=True)


@dataclass
class PPOConfig:
    hidden_sizes: tuple[int, int] = (64, 64)
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    rollout_steps: int = 1024
    update_epochs: int = 6
    minibatch_size: int = 128


class NumpyPPO:
    """Dependency-light PPO used for local verification when SB3/PyTorch is absent."""

    def __init__(self, config: PPOConfig | None = None, seed: int = 0):
        self.config = config or PPOConfig()
        self.rng = np.random.default_rng(seed)
        hidden = list(self.config.hidden_sizes)
        self.actor = MLP([OBSERVATION_SIZE, *hidden, 5], seed=seed)
        self.critic = MLP([OBSERVATION_SIZE, *hidden, 1], seed=seed + 1)
        self.actor_opt = Adam(self.actor.parameters, self.config.learning_rate)
        self.critic_opt = Adam(self.critic.parameters, self.config.learning_rate)
        self.total_steps = 0
        self._vector_obs: np.ndarray | None = None
        self._vector_returns: np.ndarray | None = None
        self._vector_env_count = 0

    def probabilities(self, observations: np.ndarray) -> np.ndarray:
        obs = np.atleast_2d(observations).astype(np.float32)
        return _softmax(self.actor.forward(obs))

    def predict(self, observation: np.ndarray, deterministic: bool = True) -> int:
        probs = self.probabilities(observation)[0]
        if deterministic:
            return int(np.argmax(probs))
        return int(self.rng.choice(5, p=probs))

    def sample_actions(self, probabilities: np.ndarray) -> np.ndarray:
        """Vectorized categorical sampling for a batch of environments."""
        cumulative = np.cumsum(probabilities, axis=1)
        draws = self.rng.random((len(probabilities), 1))
        return np.sum(draws > cumulative, axis=1).clip(0, 4).astype(np.int64)

    def value(self, observations: np.ndarray) -> np.ndarray:
        obs = np.atleast_2d(observations).astype(np.float32)
        return self.critic.forward(obs).reshape(-1)

    def _collect_vectorized(self, envs: Sequence[LEDGridEnv], n_steps: int):
        envs = list(envs)
        if not envs:
            raise ValueError("at least one environment is required")
        n_envs = len(envs)
        vector_steps = int(np.ceil(n_steps / n_envs))
        if self._vector_obs is None or self._vector_env_count != n_envs:
            self._vector_obs = np.stack([env.reset()[0] for env in envs])
            self._vector_returns = np.zeros(n_envs, dtype=np.float32)
            self._vector_env_count = n_envs

        observations = np.empty(
            (vector_steps, n_envs, OBSERVATION_SIZE), dtype=np.float32
        )
        actions = np.empty((vector_steps, n_envs), dtype=np.int64)
        old_logp = np.empty((vector_steps, n_envs), dtype=np.float32)
        rewards = np.empty((vector_steps, n_envs), dtype=np.float32)
        values = np.empty((vector_steps, n_envs), dtype=np.float32)
        next_values = np.empty((vector_steps, n_envs), dtype=np.float32)
        dones = np.empty((vector_steps, n_envs), dtype=np.float32)
        episode_returns = []
        episode_success = []

        obs_batch = self._vector_obs
        current_returns = self._vector_returns
        for t in range(vector_steps):
            probabilities = self.probabilities(obs_batch)
            action_batch = self.sample_actions(probabilities)
            value_batch = self.value(obs_batch)
            next_obs_batch = np.empty_like(obs_batch)
            reward_batch = np.empty(n_envs, dtype=np.float32)
            done_batch = np.zeros(n_envs, dtype=bool)

            for i, env in enumerate(envs):
                next_obs, reward, terminated, truncated, info = env.step(
                    int(action_batch[i])
                )
                done = terminated or truncated
                reward_batch[i] = reward
                done_batch[i] = done
                current_returns[i] += reward
                if done:
                    episode_returns.append(float(current_returns[i]))
                    episode_success.append(info["event"] == "goal")
                    current_returns[i] = 0.0
                    next_obs, _ = env.reset()
                next_obs_batch[i] = next_obs

            next_value_batch = self.value(next_obs_batch)
            next_value_batch[done_batch] = 0.0
            observations[t] = obs_batch
            actions[t] = action_batch
            old_logp[t] = np.log(
                probabilities[np.arange(n_envs), action_batch] + 1e-8
            )
            rewards[t] = reward_batch
            values[t] = value_batch
            next_values[t] = next_value_batch
            dones[t] = done_batch.astype(np.float32)
            obs_batch = next_obs_batch

        self._vector_obs = obs_batch
        self._vector_returns = current_returns
        advantages = np.zeros_like(rewards)
        gae = np.zeros(n_envs, dtype=np.float32)
        for t in reversed(range(vector_steps)):
            not_done = 1.0 - dones[t]
            delta = rewards[t] + self.config.gamma * next_values[t] - values[t]
            gae = delta + self.config.gamma * self.config.gae_lambda * not_done * gae
            advantages[t] = gae
        returns = advantages + values
        actual_steps = vector_steps * n_envs
        self.total_steps += actual_steps
        return {
            "obs": observations.reshape(-1, OBSERVATION_SIZE),
            "actions": actions.reshape(-1),
            "old_logp": old_logp.reshape(-1),
            "advantages": advantages.reshape(-1),
            "returns": returns.reshape(-1),
            "episode_returns": episode_returns,
            "episode_success": episode_success,
            "actual_steps": actual_steps,
            "num_envs": n_envs,
        }

    def _collect(self, env: LEDGridEnv, n_steps: int):
        return self._collect_vectorized([env], n_steps)

    def _update(self, batch) -> dict[str, float]:
        obs = batch["obs"]
        actions = batch["actions"]
        old_logp = batch["old_logp"]
        advantages = batch["advantages"]
        returns = batch["returns"]
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        n = len(obs)
        actor_losses = []
        critic_losses = []
        entropies = []

        for _ in range(self.config.update_epochs):
            order = self.rng.permutation(n)
            for start in range(0, n, self.config.minibatch_size):
                idx = order[start : start + self.config.minibatch_size]
                x = obs[idx]
                a = actions[idx]
                adv = advantages[idx]
                old_lp = old_logp[idx]
                target = returns[idx]
                m = len(idx)

                logits, actor_cache = self.actor.forward(x, cache=True)
                probs = _softmax(logits)
                log_probs = np.log(probs + 1e-8)
                new_lp = log_probs[np.arange(m), a]
                ratio = np.exp(np.clip(new_lp - old_lp, -20.0, 20.0))
                clipped = np.clip(
                    ratio,
                    1.0 - self.config.clip_range,
                    1.0 + self.config.clip_range,
                )
                surr1 = ratio * adv
                surr2 = clipped * adv
                active = (surr1 <= surr2).astype(np.float32)
                grad_logp = -(adv * ratio * active) / m
                one_hot = np.zeros_like(probs)
                one_hot[np.arange(m), a] = 1.0
                grad_logits = grad_logp[:, None] * (one_hot - probs)

                entropy_per = -np.sum(probs * log_probs, axis=1)
                entropy_grad = (
                    self.config.entropy_coef
                    * probs
                    * (log_probs + entropy_per[:, None])
                    / m
                )
                grad_logits += entropy_grad
                actor_grads = self.actor.backward(grad_logits, actor_cache)
                self.actor_opt.step(actor_grads)

                values, critic_cache = self.critic.forward(x, cache=True)
                values = values.reshape(-1)
                value_error = values - target
                grad_value = (
                    self.config.value_coef * value_error / m
                ).reshape(-1, 1)
                critic_grads = self.critic.backward(grad_value, critic_cache)
                self.critic_opt.step(critic_grads)

                actor_losses.append(float(-np.mean(np.minimum(surr1, surr2))))
                critic_losses.append(float(0.5 * np.mean(value_error**2)))
                entropies.append(float(np.mean(entropy_per)))
        return {
            "actor_loss": float(np.mean(actor_losses)),
            "critic_loss": float(np.mean(critic_losses)),
            "entropy": float(np.mean(entropies)),
        }

    def learn(
        self,
        env: LEDGridEnv | Sequence[LEDGridEnv],
        total_timesteps: int,
        progress_callback: Callable[[dict], None] | None = None,
    ) -> list[dict]:
        history = []
        envs = [env] if isinstance(env, LEDGridEnv) else list(env)
        if not envs:
            raise ValueError("at least one environment is required")
        updates = int(np.ceil(total_timesteps / self.config.rollout_steps))
        for update in range(updates):
            batch = self._collect_vectorized(envs, self.config.rollout_steps)
            metrics = self._update(batch)
            metrics.update(
                {
                    "update": update + 1,
                    "total_steps": self.total_steps,
                    "mean_episode_return": float(
                        np.mean(batch["episode_returns"])
                        if batch["episode_returns"]
                        else np.nan
                    ),
                    "rollout_success_rate": float(
                        np.mean(batch["episode_success"])
                        if batch["episode_success"]
                        else np.nan
                    ),
                    "num_envs": batch["num_envs"],
                    "batch_steps": batch["actual_steps"],
                }
            )
            history.append(metrics)
            if progress_callback:
                progress_callback(metrics)
        return history

    def save(self, path: str | Path) -> None:
        data = {}
        data.update(self.actor.state_dict("actor"))
        data.update(self.critic.state_dict("critic"))
        data.update(self.actor_opt.state_dict("actor_opt"))
        data.update(self.critic_opt.state_dict("critic_opt"))
        data["total_steps"] = np.asarray([self.total_steps], dtype=np.int64)
        for key, value in asdict(self.config).items():
            if key == "hidden_sizes":
                data[f"config_{key}"] = np.asarray(value, dtype=np.int32)
            elif isinstance(value, int):
                data[f"config_{key}"] = np.asarray([value], dtype=np.int64)
            else:
                data[f"config_{key}"] = np.asarray([value], dtype=np.float64)
        data["rng_state_json"] = np.asarray(
            [json.dumps(self.rng.bit_generator.state)], dtype=np.str_
        )
        save_npz(path, data)

    @classmethod
    def load(cls, path: str | Path) -> "NumpyPPO":
        with np.load(path) as data:
            if "config_learning_rate" in data:
                config = PPOConfig(
                    hidden_sizes=tuple(map(int, data["config_hidden_sizes"])),
                    learning_rate=float(data["config_learning_rate"][0]),
                    gamma=float(data["config_gamma"][0]),
                    gae_lambda=float(data["config_gae_lambda"][0]),
                    clip_range=float(data["config_clip_range"][0]),
                    entropy_coef=float(data["config_entropy_coef"][0]),
                    value_coef=float(data["config_value_coef"][0]),
                    rollout_steps=int(data["config_rollout_steps"][0]),
                    update_epochs=int(data["config_update_epochs"][0]),
                    minibatch_size=int(data["config_minibatch_size"][0]),
                )
            else:
                config = PPOConfig()
            model = cls(config=config)
            model.actor.load_state_dict(data, "actor")
            model.critic.load_state_dict(data, "critic")
            model.actor_opt = Adam(model.actor.parameters, model.config.learning_rate)
            model.critic_opt = Adam(model.critic.parameters, model.config.learning_rate)
            model.actor_opt.load_state_dict(data, "actor_opt")
            model.critic_opt.load_state_dict(data, "critic_opt")
            model.total_steps = int(data["total_steps"][0])
            if "rng_state_json" in data:
                model.rng.bit_generator.state = json.loads(str(data["rng_state_json"][0]))
        return model

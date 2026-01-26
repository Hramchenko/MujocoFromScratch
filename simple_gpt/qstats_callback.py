import numpy as np
import torch as th

from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import *

def obs_to_tensor(self, observation: Union[np.ndarray, dict[str, np.ndarray]]) -> tuple[PyTorchObs, bool]:
        """
        Convert an input observation to a PyTorch tensor that can be fed to a model.
        Includes sugar-coating to handle different observations (e.g. normalizing images).

        :param observation: the input observation
        :return: The observation as PyTorch tensor
            and whether the observation is vectorized or not
        """
        vectorized_env = False
        if isinstance(observation, dict):
            assert isinstance(
                self.observation_space, spaces.Dict
            ), f"The observation provided is a dict but the obs space is {self.observation_space}"
            # need to copy the dict as the dict in VecFrameStack will become a torch tensor
            observation = copy.deepcopy(observation)
            for key, obs in observation.items():
                obs_space = self.observation_space.spaces[key]
                if is_image_space(obs_space):
                    obs_ = maybe_transpose(obs, obs_space)
                else:
                    if th.is_tensor(obs):
                        obs = obs.cpu()
                    obs_ = np.array(obs)
                vectorized_env = vectorized_env or is_vectorized_observation(obs_, obs_space)
                # Add batch dimension if needed
                observation[key] = obs_.reshape((-1, *self.observation_space[key].shape))  # type: ignore[misc]

        elif is_image_space(self.observation_space):
            # Handle the different cases for images
            # as PyTorch use channel first format
            observation = maybe_transpose(observation, self.observation_space)

        else:
            observation = np.array(observation)

        if not isinstance(observation, dict):
            # Dict obs need to be handled separately
            vectorized_env = is_vectorized_observation(observation, self.observation_space)
            # Add batch dimension if needed
            observation = observation.reshape((-1, *self.observation_space.shape))  # type: ignore[misc]

        obs_tensor = obs_as_tensor(observation, self.device)
        return obs_tensor, vectorized_env


class QStatsCallback(BaseCallback):
    """
    Logs critic/Q diagnostics to spot 'Q drift/explosion' and entropy collapse.

    Works with SB3-contrib TQC (and usually SAC/TD3-style critics too),
    including MultiInputPolicy (dict observations) and HER replay buffer.

    Logs (approx):
      - diag/q_pi_mean, diag/q_pi_std: Q(s, pi(s)) mean/std over a replay sample
      - diag/q_buf_mean, diag/q_buf_std: Q(s, a_buffer) mean/std
      - diag/q_abs_max: max absolute Q seen in the sample
      - diag/log_prob_mean, diag/entropy_mean: actor log-prob stats (if available)
      - diag/nan_frac: fraction of NaNs/Infs in Q outputs
    """

    def __init__(self, sample_size: int = 1024, log_every_rollouts: int = 1, verbose: int = 0):
        super().__init__(verbose=verbose)
        self.sample_size = int(sample_size)
        self.log_every_rollouts = int(max(1, log_every_rollouts))
        self._rollouts = 0

    def _on_rollout_end(self) -> None:
        self._rollouts += 1
        if (self._rollouts % self.log_every_rollouts) != 0:
            return

        rb = getattr(self.model, "replay_buffer", None)
        if rb is None:
            return

        # Some buffers expose size(), others use len(rb)
        try:
            rb_size = rb.size()
        except Exception:
            try:
                rb_size = len(rb)
            except Exception:
                return

        if rb_size < self.sample_size:
            return

        # VecNormalize support (important if you normalize obs/reward)
        vec_norm = getattr(self.model, "_vec_normalize_env", None)

        try:
            batch = rb.sample(self.sample_size, env=vec_norm)
        except TypeError:
            batch = rb.sample(self.sample_size)

        policy = self.model.policy
        device = policy.device if hasattr(policy, "device") else th.device("cpu")

        # Convert observations to torch tensors the SB3 way (handles dict obs)
        obs_t, _ = obs_to_tensor(policy, batch.observations)

        # Buffer actions as torch
        act_buf = batch.actions
        if not isinstance(act_buf, th.Tensor):
            act_buf = th.as_tensor(act_buf, device=device)
        else:
            act_buf = act_buf.to(device)

        # --- Helper: compute Q stats robustly for scalar or quantile critics ---
        def _critic_to_scalar(q_out: th.Tensor) -> th.Tensor:
            """
            If q_out is (B, n_quantiles) -> mean over quantiles.
            If q_out is (B, 1) or (B,) -> squeeze to (B,).
            """
            if q_out.dim() >= 2:
                # (B, n_quantiles) or (B, 1)
                return q_out.mean(dim=-1)
            return q_out

        def _eval_q(obs, actions) -> th.Tensor:
            # Returns per-sample scalar Q averaged over critics (+ over quantiles if present)
            q_raw = policy.critic(obs, actions)
            if isinstance(q_raw, (tuple, list)):
                qs = []
                for q_i in q_raw:
                    qs.append(_critic_to_scalar(q_i))
                q_stack = th.stack(qs, dim=0)  # (n_critics, B)
                return q_stack.mean(dim=0)     # (B,)
            else:
                return _critic_to_scalar(q_raw).view(-1)  # (B,)

        with th.no_grad():
            # Actor actions + log-prob (if available)
            log_prob = None
            if hasattr(policy, "actor") and hasattr(policy.actor, "action_log_prob"):
                act_pi, log_prob = policy.actor.action_log_prob(obs_t)
            elif hasattr(policy, "action_log_prob"):
                act_pi, log_prob = policy.action_log_prob(obs_t)
            elif hasattr(policy, "actor"):
                act_pi = policy.actor(obs_t)
            else:
                # As a fallback: use buffer actions (not ideal, but avoids crashing)
                act_pi = act_buf

            # Ensure tensor + device
            if not isinstance(act_pi, th.Tensor):
                act_pi = th.as_tensor(act_pi, device=device)
            else:
                act_pi = act_pi.to(device)

            # Q(s, pi(s)) and Q(s, a_buf)
            q_pi = _eval_q(obs_t, act_pi)
            q_buf = _eval_q(obs_t, act_buf)

            # NaN/Inf diagnostics
            q_all = th.cat([q_pi, q_buf], dim=0)
            finite_mask = th.isfinite(q_all)
            nan_frac = 1.0 - (finite_mask.float().mean().item() if q_all.numel() else 1.0)

            # Stats
            q_pi_mean = q_pi.mean().item()
            q_pi_std = q_pi.std(unbiased=False).item()
            q_buf_mean = q_buf.mean().item()
            q_buf_std = q_buf.std(unbiased=False).item()
            q_abs_max = q_all.abs().max().item()

            # Log
            self.logger.record("diag/q_pi_mean", q_pi_mean)
            self.logger.record("diag/q_pi_std", q_pi_std)
            self.logger.record("diag/q_buf_mean", q_buf_mean)
            self.logger.record("diag/q_buf_std", q_buf_std)
            self.logger.record("diag/q_abs_max", q_abs_max)
            self.logger.record("diag/nan_frac", nan_frac)

            if log_prob is not None:
                if not isinstance(log_prob, th.Tensor):
                    log_prob = th.as_tensor(log_prob, device=device)
                else:
                    log_prob = log_prob.to(device)

                log_prob_mean = log_prob.mean().item()
                entropy_mean = (-log_prob).mean().item()  # SAC-style entropy proxy

                self.logger.record("diag/log_prob_mean", log_prob_mean)
                self.logger.record("diag/entropy_mean", entropy_mean)

    def _on_step(self) -> bool:
        return True

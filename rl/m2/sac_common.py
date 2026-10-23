"""M2 off-policy fallback: skrl SAC models and a skrl wrapper around ResidualEnv (shared by train_sac.py and eval.py)."""
import gymnasium
import numpy as np
import torch
import torch.nn as nn
from skrl.agents.torch.sac import SAC as SAC_BASE
from skrl.envs.wrappers.torch.base import Wrapper
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model

HIDDEN = (256, 256, 128)


def _mlp(n_in, n_out, hidden=HIDDEN):
    layers, d = [], n_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ELU()]
        d = h
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


class Policy(GaussianMixin, Model):
    """Gaussian residual policy; last layer zero-initialised so the initial policy is exactly the base (B1 or nominal)."""

    def __init__(self, observation_space, action_space, device, init_std=0.1, max_std=0.15, min_std=0.05):
        Model.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
        GaussianMixin.__init__(self, clip_actions=True, clip_log_std=True, min_log_std=float(np.log(min_std)), max_log_std=float(np.log(max_std)))
        self.net = _mlp(self.num_observations, self.num_actions)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.log_std_parameter = nn.Parameter(torch.full((self.num_actions,), float(np.log(init_std))))

    def compute(self, inputs, role=""):
        return self.net(inputs["observations"]), {"log_std": self.log_std_parameter}


class Critic(DeterministicMixin, Model):
    """Q(s, a) on the privileged critic observation ('states')."""

    def __init__(self, observation_space, state_space, action_space, device):
        Model.__init__(self, observation_space=observation_space, state_space=state_space, action_space=action_space, device=device)
        DeterministicMixin.__init__(self)
        self.net = _mlp(self.num_states + self.num_actions, 1)

    def compute(self, inputs, role=""):
        return self.net(torch.cat([inputs["states"], inputs["taken_actions"]], -1)), {}


class ResidualSkrlWrapper(Wrapper):
    """rsl_rl-style ResidualEnv (obs dict policy/critic, step -> obs, rew, done, extras) as a skrl single-agent env."""

    def __init__(self, env):
        super().__init__(env)
        obs = env.get_observations()
        self._obs_space = gymnasium.spaces.Box(-np.inf, np.inf, (obs['policy'].shape[1],), np.float32)
        self._state_space = gymnasium.spaces.Box(-np.inf, np.inf, (obs['critic'].shape[1],), np.float32)
        # pre-tanh residual box: tanh(2) = 0.96 of the residual range; bounded so Q is never queried on extrapolated actions
        self._act_space = gymnasium.spaces.Box(-2.0, 2.0, (env.num_actions,), np.float32)
        self._states = obs['critic']
        self._observations = obs['policy']
        self._reset_once = True

    @property
    def observation_space(self):
        return self._obs_space

    @property
    def state_space(self):
        return self._state_space

    @property
    def action_space(self):
        return self._act_space

    def reset(self):
        if self._reset_once:                       # the env resets finished episodes itself inside step()
            obs, _ = self._env.reset()
            self._observations, self._states = obs['policy'], obs['critic']
            self._reset_once = False
        return self._observations, {}

    def step(self, actions):
        obs, rew, done, extras = self._env.step(actions)
        timeout = extras['time_outs']
        terminated = done & ~timeout
        self._observations, self._states = obs['policy'], obs['critic']
        log = {k: torch.tensor(v) for k, v in extras.get('log', {}).items() if np.isfinite(v)}
        return self._observations, rew.view(-1, 1), terminated.view(-1, 1), timeout.view(-1, 1), {'log': log}

    def state(self):
        return self._states

    def render(self, *args, **kwargs):
        return None

    def close(self):
        pass


def load_sac_policy(checkpoint, env, device):
    """Deterministic policy (mean action) with the training observation scaler, for eval.py."""
    from skrl.resources.preprocessors.torch import RunningStandardScaler
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    w = ResidualSkrlWrapper(env)
    pol = Policy(w.observation_space, w.action_space, device).to(device)
    pol.load_state_dict(ck['policy'])
    scaler = RunningStandardScaler(size=w.observation_space, device=device)
    scaler.load_state_dict(ck['observation_preprocessor'])
    pol.eval()

    def act(obs):
        if not torch.is_tensor(obs):               # rsl_rl-style observation dict / TensorDict
            obs = obs['policy']
        with torch.no_grad():
            mean, _ = pol.compute({"observations": scaler(obs, train=False)})
        return mean.clamp(-2.0, 2.0)
    return act


class SACBC(SAC_BASE):
    """SAC with a TD3+BC-style actor loss: -lambda*Q + ||mu(s) - 0||^2, lambda = bc_alpha / mean|Q| (Fujimoto & Gu 2021).

    The behaviour prior is the base policy (residual 0), so the actor only leaves 0 where Q is confidently better.
    SAC-2b/2c/2d showed the plain actor loss driving the residual off-support (critic extrapolation) within 150 steps.
    """

    def __init__(self, *args, bc_alpha=2.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.bc_alpha = bc_alpha

    def update(self, *, timestep: int, timesteps: int) -> None:
        import torch.nn.functional as F
        from torch import nn as _nn
        for _ in range(self.cfg.gradient_steps):
            (s_obs, s_states, s_act, s_rew, s_nobs, s_nstates, s_term) = self.memory.sample(names=self._tensors_names, batch_size=self.cfg.batch_size)[0]
            inputs = {"observations": self._observation_preprocessor(s_obs, train=True), "states": self._state_preprocessor(s_states, train=True)}
            next_inputs = {"observations": self._observation_preprocessor(s_nobs, train=True), "states": self._state_preprocessor(s_nstates, train=True)}
            with torch.no_grad():
                next_actions, outputs = self.policy.act(next_inputs, role="policy")
                tq1, _ = self.target_critic_1.act({**next_inputs, "taken_actions": next_actions}, role="target_critic_1")
                tq2, _ = self.target_critic_2.act({**next_inputs, "taken_actions": next_actions}, role="target_critic_2")
                tq = torch.min(tq1, tq2) - self._entropy_coefficient * outputs["log_prob"]
                target_values = s_rew + self.cfg.discount_factor * s_term.logical_not() * tq
            q1, _ = self.critic_1.act({**inputs, "taken_actions": s_act}, role="critic_1")
            q2, _ = self.critic_2.act({**inputs, "taken_actions": s_act}, role="critic_2")
            critic_loss = (F.mse_loss(q1, target_values) + F.mse_loss(q2, target_values)) / 2
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            if self.cfg.grad_norm_clip > 0:
                _nn.utils.clip_grad_norm_(list(self.critic_1.parameters()) + list(self.critic_2.parameters()), self.cfg.grad_norm_clip)
            self.critic_optimizer.step()
            # actor: normalised Q term + behaviour-cloning pull of the mean action to the base (0)
            actions, outputs = self.policy.act(inputs, role="policy")
            pq1, _ = self.critic_1.act({**inputs, "taken_actions": actions}, role="critic_1")
            pq2, _ = self.critic_2.act({**inputs, "taken_actions": actions}, role="critic_2")
            pq = torch.min(pq1, pq2)
            lam = self.bc_alpha / pq.abs().mean().detach().clamp(min=1e-3)
            bc = outputs["mean_actions"].pow(2).sum(-1, keepdim=True)
            policy_loss = (self._entropy_coefficient * outputs["log_prob"] - lam * pq + bc).mean()
            self.policy_optimizer.zero_grad()
            policy_loss.backward()
            if self.cfg.grad_norm_clip > 0:
                _nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.grad_norm_clip)
            self.policy_optimizer.step()
            self.target_critic_1.update_parameters(self.critic_1, polyak=self.cfg.polyak)
            self.target_critic_2.update_parameters(self.critic_2, polyak=self.cfg.polyak)
            if self.write_interval > 0:
                self.track_data("Loss / Policy loss", policy_loss.item())
                self.track_data("Loss / Critic loss", critic_loss.item())
                self.track_data("Loss / BC term", bc.mean().item())
                self.track_data("Q-network / Q1 (mean)", q1.mean().item())
                self.track_data("Q-network / Q (policy, mean)", pq.mean().item())
                self.track_data("Target / Target (max)", target_values.max().item())
                self.track_data("Target / Target (mean)", target_values.mean().item())

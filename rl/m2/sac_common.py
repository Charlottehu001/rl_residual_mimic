"""M2 off-policy fallback: skrl SAC models and a skrl wrapper around ResidualEnv (shared by train_sac.py and eval.py)."""
import gymnasium
import numpy as np
import torch
import torch.nn as nn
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

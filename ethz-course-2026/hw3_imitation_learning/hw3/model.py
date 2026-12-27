"""Model definitions for SO-100 imitation policies."""

from __future__ import annotations

import abc
from typing import Literal, TypeAlias

import torch
from torch import nn


class BasePolicy(nn.Module, metaclass=abc.ABCMeta):
    """Base class for action chunking policies."""

    def __init__(self, state_dim: int, action_dim: int, chunk_size: int) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size

    @abc.abstractmethod
    def compute_loss(self, state: torch.Tensor, action_chunk: torch.Tensor) -> torch.Tensor:
        """Compute training loss for a batch."""
        raise NotImplementedError

    @abc.abstractmethod
    def sample_actions(self, state: torch.Tensor) -> torch.Tensor:
        """Generate a chunk of actions with shape (batch, chunk_size, action_dim)."""
        raise NotImplementedError


class ObstaclePolicy(BasePolicy):
    """Predicts action chunks with an MSE loss.

    A simple MLP that maps a state vector to a flat action chunk
    (chunk_size * action_dim) and reshapes to (B, chunk_size, action_dim).
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        d_model: int = 128,
        depth: int = 2,
    ) -> None:
        super().__init__(state_dim, action_dim, chunk_size)

        # depth = number of hidden layers, d_model = width of each one
        layers: list[nn.Module] = [nn.Linear(state_dim, d_model), nn.ReLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(d_model, d_model), nn.ReLU()]
        # No ReLU after the last layer: actions can be negative
        layers.append(nn.Linear(d_model, chunk_size * action_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Map (B, state_dim) to an action chunk (B, chunk_size, action_dim)."""
        flat = self.net(state)  # (B, chunk_size * action_dim)
        return flat.reshape(state.shape[0], self.chunk_size, self.action_dim)

    def compute_loss(self, state: torch.Tensor, action_chunk: torch.Tensor) -> torch.Tensor:
        """Training: compare the predicted chunk with the demonstrated one."""
        pred = self(state)
        return nn.functional.mse_loss(pred, action_chunk)

    def sample_actions(self, state: torch.Tensor) -> torch.Tensor:
        """Running the robot: an MSE policy is deterministic, so just predict."""
        return self(state)


# TODO (Exercise 3): implement MultiTaskPolicy here.
class MultiTaskPolicy(BasePolicy):
    """Goal-conditioned policy for the multicube scene."""

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Return predicted action chunk of shape (B, chunk_size, action_dim)."""
        raise NotImplementedError

    def compute_loss(self, state: torch.Tensor, action_chunk: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def sample_actions(self, state: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


PolicyType: TypeAlias = Literal["obstacle", "multitask"]

class DiffusionPolicy(BasePolicy):
    """Predicts the noise in a noisy action chunk, given the state and the timestep."""

    def __init__(self, state_dim, action_dim, chunk_size, d_model=256, depth=3, num_steps=100):
        super().__init__(state_dim, action_dim, chunk_size)
        self.num_steps = num_steps

        # alpha_bar[t] = share of clean signal left: about 1 at t=0, about 0 at t=99
        s = torch.linspace(0, 1, num_steps + 1)
        f = torch.cos((s + 0.008) / 1.008 * torch.pi / 2) ** 2
        self.register_buffer("alpha_bar", (f[1:] / f[0]).clamp(min=1e-3))

        flat = chunk_size * action_dim
        self.time_embed = nn.Embedding(num_steps, 32)
        self.inp = nn.Linear(state_dim + flat + 32, d_model)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(d_model), nn.Linear(d_model, d_model),
                nn.SiLU(), nn.Linear(d_model, d_model),
            )
            for _ in range(depth)
        )
        self.out = nn.Linear(d_model, flat)

    def forward(self, state, noisy, t):
        """state (B, 10), noisy (B, 16, 4), t (B,) integers -> predicted noise (B, 16, 4)"""
        x = self.inp(torch.cat([state, noisy.flatten(1), self.time_embed(t)], dim=1))
        for block in self.blocks:
            x = x + block(x)
        return self.out(x).reshape(noisy.shape)

    def compute_loss(self, state, action_chunk):
        B = state.shape[0]
        t = torch.randint(0,100, (B,), device=state.device)  # 1. (B,)        random integers 0 to 99    -> torch.randint
        eps = torch.randn_like(action_chunk)  # 2. (B, 16, 4)  Gaussian noise             -> torch.randn_like
        ab = self.alpha_bar[t].view(B, 1, 1)  # 3. (B, 1, 1)   clean share at each t      -> self.alpha_bar[t], then .view
        noisy = ab.sqrt() * action_chunk + (1 - ab).sqrt() * eps  # 4. (B, 16, 4)  mix action_chunk and eps
        pred = self(state, noisy, t)
        return nn.functional.mse_loss(pred, eps) # 5. MSE between which two things?

    def sample_actions(self, state):
        B = state.shape[0]
        x = torch.randn(B, self.chunk_size, self.action_dim, device=state.device)  # 1. (B, 16, 4)  pure noise                 -> torch.randn(..., device=state.device)
        steps = torch.linspace(self.num_steps - 1, 0, 10).round().long().tolist()  # 99, 88, ..., 11, 0
        for i, t in enumerate(steps):
            t_batch = torch.full((B,), t, device=state.device)
            ab = self.alpha_bar[t]
            ab_next = self.alpha_bar[steps[i + 1]] if i + 1 < len(steps) else torch.ones_like(ab)
            eps = self(state, x, t_batch)  # 2. ask the network for the noise in x
            x0 = (x - (1 - ab).sqrt() * eps) / ab.sqrt()    # 3. estimate the clean chunk
            x = ab_next.sqrt() * x0 + (1 - ab_next).sqrt() * eps  # 4. re-mix x0 and eps at the next level, ab_next
        return x


def build_policy(
    policy_type: PolicyType,
    *,
    state_dim: int,
    action_dim: int,
    chunk_size: int = 16,
    d_model: int = 128,
    depth: int = 2,
) -> BasePolicy:
    if policy_type == "obstacle":
        return ObstaclePolicy(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            d_model=d_model,
            depth=depth,
        )
    if policy_type == "multitask":
        # TODO (Exercise 3): pass d_model / depth once the class accepts them
        return MultiTaskPolicy(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
        )
    if policy_type == "diffusion":
        return DiffusionPolicy(state_dim, action_dim, chunk_size)
    raise ValueError(f"Unknown policy type: {policy_type}")
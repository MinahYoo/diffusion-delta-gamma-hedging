"""과거 60일 수익률을 조건으로 앞으로 21일 수익률 경로를 만드는 조건부 DDPM."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

COND_LEN, HORIZON, HIDDEN, TIME_DIM, STEPS = 60, 21, 256, 64, 300


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.cond_encoder = nn.Sequential(nn.Linear(COND_LEN, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, HIDDEN))
        self.net = nn.Sequential(
            nn.Linear(HORIZON + HIDDEN + TIME_DIM, HIDDEN), nn.SiLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.SiLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.SiLU(),
            nn.Linear(HIDDEN, HORIZON),
        )

    @staticmethod
    def time_embed(t):
        half = TIME_DIM // 2
        freq = torch.exp(torch.arange(half, device=t.device) * -(math.log(10000) / (half - 1)))
        x = t.float().unsqueeze(1) * freq
        return torch.cat([torch.sin(x), torch.cos(x)], dim=1)

    def forward(self, x_t, t, encoded):
        return self.net(torch.cat([x_t, encoded, self.time_embed(t).expand(len(x_t), -1)], dim=1))


class Diffusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Denoiser()
        betas = torch.linspace(1e-4, 2e-2, STEPS)
        alphas = 1 - betas
        bars = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", bars)
        self.register_buffer("sqrt_alpha_bars", bars.sqrt())
        self.register_buffer("sqrt_one_minus_alpha_bars", (1 - bars).sqrt())

    def loss(self, future, past):
        """잡음을 섞은 미래 수익률에서 잡음을 맞히는 오차"""
        t = torch.randint(0, STEPS, (len(future),), device=future.device)
        noise = torch.randn_like(future)
        x_t = self.sqrt_alpha_bars[t, None] * future + self.sqrt_one_minus_alpha_bars[t, None] * noise
        return F.mse_loss(self.model(x_t, t, self.model.cond_encoder(past)), noise)

    @torch.no_grad()
    def sample(self, past):
        """past: (경로 수, 60) 정규화된 수익률. (경로 수, 21)을 돌려준다."""
        encoded = self.model.cond_encoder(past)
        x = torch.randn(len(past), HORIZON, device=past.device)
        for t in reversed(range(STEPS)):
            step = torch.tensor([t], device=past.device)
            eps = self.model(x, step, encoded).float()
            x = (x - self.betas[t] / self.sqrt_one_minus_alpha_bars[t] * eps) / self.alphas[t].sqrt()
            if t > 0:
                x = x + self.betas[t].sqrt() * torch.randn_like(x)
        return x

    @torch.no_grad()
    def sample_total_return(self, past, days):
        """days일 누적 수익률. 21일보다 길면 만든 경로를 조건에 이어 붙여 계속 뽑는다."""
        total = torch.zeros(len(past), device=past.device)
        while days > 0:
            take = min(days, HORIZON)
            path = self.sample(past)[:, :take]
            total = total + path.sum(dim=1)
            past = torch.cat([past[:, take:], path], dim=1)
            days -= take
        return total

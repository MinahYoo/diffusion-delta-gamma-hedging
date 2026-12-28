"""2000–2009년 SPY 수익률로 Diffusion 모형을 학습한다. 백테스트 기간과 겹치지 않는다."""
import torch

from data import load_market
from diffusion import COND_LEN, HORIZON, Diffusion

EPOCHS, BATCH, LR = 60, 64, 1e-3


def training_returns(market):
    r = torch.tensor(market.loc["2000-01-04":"2009-12-31", "log_return"].to_numpy(), dtype=torch.float32)
    return r, r.mean().item(), r.std().item()


if __name__ == "__main__":
    torch.manual_seed(42)
    r, mu, sd = training_returns(load_market())
    windows = ((r - mu) / sd).unfold(0, COND_LEN + HORIZON, 1)
    n_train, n_val = int(len(windows) * 0.7), int(len(windows) * 0.1)
    train, val = windows[:n_train], windows[n_train : n_train + n_val]

    model = Diffusion()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    best = float("inf")
    for epoch in range(EPOCHS):
        for batch in train[torch.randperm(len(train))].split(BATCH):
            loss = model.loss(batch[:, COND_LEN:], batch[:, :COND_LEN])
            opt.zero_grad()
            loss.backward()
            opt.step()
        schedule.step()
        with torch.no_grad():
            val_loss = model.loss(val[:, COND_LEN:], val[:, :COND_LEN]).item()
        if val_loss < best:
            best = val_loss
            torch.save(model.state_dict(), "models/diffusion.pt")
        print(f"{epoch + 1:3d}  {val_loss:.4f}")

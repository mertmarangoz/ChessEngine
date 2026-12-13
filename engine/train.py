"""Main AlphaZero loop: self-play -> replay buffer -> train -> checkpoint.

    python -m engine.train

All settings live in engine/config.py.
"""
import os
import random
import time
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from .config import Config
from .network import AlphaZeroNet
from .selfplay import play_game


def train_step(net, optimizer, batch, device):
    planes, pis, zs = zip(*batch)
    x = torch.from_numpy(np.stack(planes)).to(device)
    pi = torch.from_numpy(np.stack(pis)).to(device)
    z = torch.tensor(zs, dtype=torch.float32, device=device)

    logits, v = net(x)
    policy_loss = -(pi * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
    value_loss = F.mse_loss(v, z)
    loss = policy_loss + value_loss

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return policy_loss.item(), value_loss.item()


def main():
    cfg = Config()
    net = AlphaZeroNet(cfg).to(cfg.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    start_iter = 0
    if cfg.resume:
        ckpt = torch.load(cfg.checkpoint_path, map_location=cfg.device)
        net.load_state_dict(ckpt["net"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_iter = ckpt["iteration"] + 1

    os.makedirs(os.path.dirname(cfg.checkpoint_path), exist_ok=True)
    buffer = deque(maxlen=cfg.buffer_size)
    print(f"device={cfg.device} params={sum(p.numel() for p in net.parameters()):,}")

    for it in range(start_iter, start_iter + cfg.iterations):
        # --- Self-play ---
        t0 = time.time()
        results = []
        for _ in range(cfg.games_per_iteration):
            samples, result = play_game(net, cfg)
            buffer.extend(samples)
            results.append(result)
        print(f"[iter {it}] self-play {len(results)} games in {time.time() - t0:.0f}s "
              f"W/D/L={results.count('1-0')}/{results.count('1/2-1/2')}/{results.count('0-1')} "
              f"buffer={len(buffer)}")

        # --- Training ---
        if len(buffer) < cfg.batch_size:
            continue
        net.train()
        p_losses, v_losses = [], []
        for _ in range(cfg.train_steps_per_iteration):
            batch = random.sample(buffer, cfg.batch_size)
            pl, vl = train_step(net, optimizer, batch, cfg.device)
            p_losses.append(pl)
            v_losses.append(vl)
        print(f"[iter {it}] policy_loss={np.mean(p_losses):.3f} value_loss={np.mean(v_losses):.3f}")

        torch.save({"net": net.state_dict(), "optimizer": optimizer.state_dict(), "iteration": it},
                   cfg.checkpoint_path)


if __name__ == "__main__":
    main()

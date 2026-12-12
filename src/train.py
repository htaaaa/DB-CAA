"""DB-CAA optimization and controlled changes to supervision and adaptation."""
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from model import Model, balanced_loss, seeded_forward, state_hash, _balanced_anchor_indices, cosine_lr
ARMS = {'CORAL-5pct': (0.05, False), 'MMD-5pct': (0.05, False), 'NoAdv': (0.0, False), 'DANN-5pct': (0.05, False), 'DANN-20pct': (0.2, False), 'Shuffle-20pct': (0.2, True), 'Shuffle-5pct': (0.05, True)}
CFG = dict(steps=120, warmup=40, ramp=20, eta=0.04, lr=0.002, wd=0.01, critic_steps=3, coefficient_cap=10.0)

def norm(gs):
    return float(torch.sqrt(sum((g.detach().square().sum() for g in gs))))

def train(data, arm, seed=0, cfg=None, source_only=False, private=True, target_balance=True):
    assert 'y_test' not in data and 'y_pool' not in data
    cfg = dict(CFG if cfg is None else cfg)
    strength, shuffle = ARMS[arm]
    torch.set_num_threads(1)
    m = Model(data['d_low'], data['d_t'], seed)
    with torch.random.fork_rng():
        torch.manual_seed(69200 + seed)
        critic = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 1))
    params = list(m.G.parameters()) + list(m.C.parameters()) if source_only or not private else list(m.parameters())
    gp = list(m.G.parameters())
    opt = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=cfg['wd'])
    dop = torch.optim.AdamW(critic.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    src_rng = np.random.default_rng(seed)
    anc_rng = np.random.default_rng(67002 + seed)
    unl_rng = np.random.default_rng(69300 + seed)
    shuffle_rng = np.random.default_rng(69400 + seed)
    xs = torch.tensor(data['xs'])
    ys = torch.tensor(data['ys'], dtype=torch.float32)
    xt = torch.tensor(data['xt_shared'])
    xf = torch.tensor(data['xt_full'])
    ay = np.asarray(data['anchor_y'])
    idx = np.asarray(data['anchor_idx'])
    rest = np.asarray(data['rest_idx'])
    beta = 0.0 if source_only or not private else 0.5 * len(ay) / (len(ay) + 25)
    target_loss = balanced_loss if target_balance else F.binary_cross_entropy_with_logits
    source_stream = hashlib.sha256()
    anchor_stream = hashlib.sha256()
    history = []
    warm_hash = None
    for t in range(cfg['steps']):
        for optimizer in (opt, dop):
            for group in optimizer.param_groups:
                group['lr'] = cosine_lr(t, cfg['steps'], cfg['lr'], 0.1)
        si = src_rng.integers(0, len(xs), size=64)
        ai = None if source_only else _balanced_anchor_indices(ay, 32, anc_rng) if target_balance else anc_rng.integers(0, len(ay), size=32)
        source_stream.update(si.astype('<i8').tobytes())
        if ai is not None:
            anchor_stream.update(ai.astype('<i8').tobytes())
        if not source_only:
            ya = torch.tensor(ay[ai], dtype=torch.float32)
            ia = idx[ai]
        m.train()
        loss = F.binary_cross_entropy_with_logits(seeded_forward(m.ot, xs[si], 72000 + seed + 3 * t), ys[si])
        if not source_only:
            loss = loss + cfg['eta'] * target_loss(seeded_forward(m.ot, xt[ia], 72001 + seed + 3 * t), ya)
            if private:
                loss = loss + cfg['eta'] * target_loss(seeded_forward(m.full, xf[ia], 72002 + seed + 3 * t), ya)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gs = [p.grad.detach().clone() for p in gp]
        nt = norm(gs)
        ramp = min(1.0, max(0.0, (t + 1 - cfg['warmup']) / cfg['ramp']))
        na = scale = ratio = cos = dloss = 0.0
        if strength > 0 and ramp > 0:
            ui = unl_rng.choice(rest, 64, replace=len(rest) < 64)
            z = seeded_forward(m.G, torch.cat([xs[si], xt[ui]]), 69500 + seed + 3 * t)
            if arm in ('CORAL-5pct', 'MMD-5pct'):
                zs, zt = (z[:len(si)], z[len(si):])
                if arm == 'CORAL-5pct':
                    zs = zs - zs.mean(0)
                    zt = zt - zt.mean(0)
                    cs = zs.T @ zs / (len(zs) - 1)
                    ct = zt.T @ zt / (len(zt) - 1)
                    ld = (cs - ct).square().sum()
                else:
                    distances = torch.cdist(z, z).square()
                    off = distances.detach()[~torch.eye(len(z), dtype=torch.bool)]
                    bandwidth = off[off > 0].median().clamp_min(1e-08)
                    kernel = sum((torch.exp(-distances / (bandwidth * mult)) for mult in (0.5, 1.0, 2.0))) / 3.0
                    n = len(zs)
                    ld = kernel[:n, :n].mean() + kernel[n:, n:].mean() - 2 * kernel[:n, n:].mean()
                ga = torch.autograd.grad(ld, gp)
            else:
                domain = torch.cat([torch.zeros(len(si)), torch.ones(len(ui))])
                if shuffle:
                    domain = domain[shuffle_rng.permutation(len(domain))]
                for _ in range(cfg['critic_steps']):
                    dop.zero_grad(set_to_none=True)
                    ld = F.binary_cross_entropy_with_logits(critic(z.detach()).squeeze(-1), domain)
                    ld.backward()
                    dop.step()
                for p in critic.parameters():
                    p.requires_grad_(False)
                ld = F.binary_cross_entropy_with_logits(critic(z).squeeze(-1), domain)
                ga = torch.autograd.grad(-ld, gp)
                for p in critic.parameters():
                    p.requires_grad_(True)
            na = norm(ga)
            scale = min(cfg['coefficient_cap'], strength * ramp * nt / max(na, 1e-12))
            ratio = scale * na / max(nt, 1e-12)
            cos = float(sum(((a * b).sum() for a, b in zip(gs, ga))) / max(nt * na, 1e-12))
            for p, g, a in zip(gp, gs, ga):
                p.grad = g + scale * a.detach()
            dloss = float(ld.detach())
        opt.step()
        if t + 1 == cfg['warmup']:
            warm_hash = state_hash(m.state_dict())
        history.append(dict(step=t + 1, task_loss=float(loss.detach()), task_gradient=nt, adversarial_gradient=na, coefficient=scale, effective_ratio=ratio, requested_ratio=strength * ramp, gradient_cosine=cos, domain_loss=dloss))
    m.eval()
    test = np.asarray(data['test_idx'])
    with torch.no_grad():
        lo = m.ot(xt[test])
        lf = m.full(xf[test])
        logit = (1 - beta) * lo + beta * lf
        prob = torch.sigmoid(logit).numpy()
    assert np.isfinite(prob).all()
    return dict(test_prob=prob.tolist(), test_prob_ot=torch.sigmoid(lo).numpy().tolist(), test_prob_full=torch.sigmoid(lf).numpy().tolist(), test_logit_ot=lo.numpy().tolist(), test_logit_full=lf.numpy().tolist(), beta=beta, cfg=cfg, history=history, warmup_state_hash=warm_hash, final_state_hash=state_hash(m.state_dict()), source_batch_stream_hash=source_stream.hexdigest(), anchor_batch_stream_hash=anchor_stream.hexdigest(), source_only_fallback=source_only)

"""Adapted from OpenJev-RLCD estimators.py (MIT); see THIRD_PARTY_NOTICES.md.

The answer readout is differentiable; sampled rationale tokens are constants.
The score-function coefficient scales both reward and sampled sequence KL.
"""
import torch


def proper_score(probabilities, target):
    return 2 * (probabilities * target).sum(-1) - probabilities.square().sum(-1)


def rlcd_loss(u, logp, target, *, reference_logp=None, kl_beta=0.0,
              sf_coef=1.0, diversity_weight=0.0):
    m = u.shape[0]
    lam = diversity_weight
    if not 0 <= lam <= 1 or sf_coef < 0 or kl_beta < 0:
        raise ValueError("invalid objective coefficients")
    if lam and m < 3:
        raise ValueError("mixture estimator requires M >= 3")
    if sf_coef and m < 2:
        raise ValueError("REINFORCE requires M >= 2")
    scores = proper_score(u, target)
    value = scores.mean()
    local = scores.detach() / m
    advantage = local - (local.sum() - local) / (m - 1) if m > 1 else local * 0
    if lam:
        gram = u @ u.T
        pair = 1 / (m * (m - 1))
        mix_value = 2 * (u * target).sum() / m - pair * (gram.sum() - gram.diagonal().sum())
        ud = u.detach()
        g = ud @ ud.T
        hit = ud @ target
        mix_local = 2 * hit / m - 2 * pair * (g.sum(1) - g.diagonal())
        baselines = []
        for i in range(m):
            others = [j for j in range(m) if j != i]
            collision = sum(((ud.sum(0) - ud[i] - ud[j]) / (m - 2)) @ ud[j] for j in others)
            baselines.append(2 * hit[others].mean() / m - 2 * pair * collision)
        mix_advantage = mix_local - torch.stack(baselines)
        value = (1 - lam) * value + lam * mix_value
        advantage = (1 - lam) * advantage + lam * mix_advantage
    if kl_beta:
        if reference_logp is None or not sf_coef:
            raise ValueError("sequence KL requires reference probabilities and score-function")
        extra = -kl_beta * (logp.detach() - reference_logp.detach()) / m
        advantage = advantage + extra - (extra.sum() - extra) / (m - 1)
    return -value - sf_coef * (advantage.detach() * logp).sum()


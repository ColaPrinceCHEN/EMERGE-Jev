import itertools

import pytest
import torch

from emerge_jev.jevlocal.objectives import proper_score, rlcd_loss


@pytest.mark.parametrize("lam", [0., .5, 1.])
@pytest.mark.parametrize("coef", [0., .3, 1.])
def test_exact_enumeration_matches_objective_gradient(lam, coef):
    theta = torch.tensor([.2, -.3, .1, .7, -.2, .4], dtype=torch.float64, requires_grad=True)
    pi = theta[:2].softmax(-1)
    # Shared parameters affect both the rationale policy and answer readouts.
    u = (theta[2:].reshape(2, 2) + theta[0]*torch.tensor([[0.,1.],[1.,0.]], dtype=torch.float64)).softmax(-1)
    q = torch.tensor([.3, .7], dtype=torch.float64)
    beta = .07 if coef else 0
    ref = torch.tensor([.6, .4], dtype=torch.float64)

    def objective(policy):
        single = (policy*proper_score(u, q)).sum()
        mixture = proper_score((policy[:,None]*u).sum(0), q)
        return (1-lam)*single+lam*mixture

    path = torch.autograd.grad(-objective(pi.detach()), theta, retain_graph=True)[0]
    full = torch.autograd.grad(-objective(pi)+beta*(pi*(pi.log()-ref.log())).sum(), theta, retain_graph=True)[0]
    expected = path+coef*(full-path)
    observed = torch.zeros_like(theta)
    for indices in itertools.product(range(2), repeat=3):
        ids = list(indices)
        loss = rlcd_loss(u[ids], pi[ids].log(), q, reference_logp=ref[ids].log(),
                         sf_coef=coef, kl_beta=beta, diversity_weight=lam)
        grad = torch.autograd.grad(loss, theta, retain_graph=True)[0]
        observed += pi[ids].prod().detach()*grad
    torch.testing.assert_close(observed, expected, rtol=1e-10, atol=1e-10)


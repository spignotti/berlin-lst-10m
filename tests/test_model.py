import torch

from blst.model.task import abs_error, pool
from blst.model.unet import ResidualUNet


def test_pool_is_exact_and_loss_ignores_invalid_cells():
    pred = torch.randn(2, 160, 160, dtype=torch.float64)
    pooled = pool(pred)
    assert pooled.shape == (2, 16, 16)
    assert torch.equal(pooled[1, 3, 5], pred[1, 30:40, 50:60].mean())
    target = torch.randn(2, 16, 16, dtype=torch.float64)
    valid = torch.ones(2, 16, 16)
    valid[0, :4] = 0
    total, count = abs_error(pooled, target, valid)
    pred[0, :40] = 1e6  # only invalid cells change
    assert torch.equal(abs_error(pool(pred), target, valid)[0], total)
    assert count == 2 * 256 - 64


def test_fresh_network_returns_the_coarse_input():
    net = ResidualUNet(5, base=8, depth=4, offset_k=270, scale_k=130)
    x = torch.randn(2, 5, 160, 160)
    coarse = 280 + 20 * torch.rand(2, 160, 160)
    for mode in (net.train, net.eval):
        mode()
        assert torch.equal(net(x, coarse), coarse)

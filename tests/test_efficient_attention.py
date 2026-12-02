import torch
import pytest

from genai_study.efficient_attention import (
    asymmetric_mask, attention_flops, attention_probs, block_energy, block_linear_flops,
    calibrate_block_mask, dense_attention, expand_block_mask, flex_window_check,
    fourier_positions, tiled_attention, tile_counts, topmass_block_mask, toy_qkv,
    window_attention, window_major_order, window_mask,
)


def rand(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


@pytest.mark.parametrize("lq,lk,bq,bk", [(32, 32, 8, 8), (30, 45, 8, 16), (7, 5, 16, 16)])
def test_tiled_online_softmax_is_exact(lq, lk, bq, bk):
    q, k, v = rand(2, lq, 6, seed=1), rand(2, lk, 6, seed=2), rand(2, lk, 3, seed=3)
    out, tiles = tiled_attention(q, k, v, bq, bk)
    assert torch.allclose(out, dense_attention(q, k, v), atol=1e-12)
    assert tiles == -(-lq // bq) * -(-lk // bk)


def test_tiled_is_stable_where_naive_exp_overflows():
    q = torch.full((4, 2), 300.0, dtype=torch.float32)
    k = torch.eye(2).repeat(2, 1) * 300.0
    v = rand(4, 3).float()
    assert torch.isinf(torch.exp(q @ k.T / 2 ** 0.5)).any()
    out, _ = tiled_attention(q, k, v, 2, 2)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, dense_attention(q, k, v), atol=1e-5)


def test_block_skipping_equals_element_mask_and_counts_tiles():
    q, k, v = rand(32, 4, seed=4), rand(32, 4, seed=5), rand(32, 4, seed=6)
    block_mask = torch.rand(4, 4, generator=torch.Generator().manual_seed(7)) > 0.5
    block_mask[torch.arange(4), torch.arange(4)] = True
    out, tiles = tiled_attention(q, k, v, 8, 8, block_mask)
    elem = expand_block_mask(block_mask, 8, 8, 32, 32)
    assert torch.allclose(out, dense_attention(q, k, v, elem), atol=1e-12)
    assert tiles == int(block_mask.sum())


def test_empty_query_tile_is_rejected():
    q = k = v = rand(8, 2)
    with pytest.raises(ValueError):
        tiled_attention(q, k, v, 4, 4, torch.tensor([[True, False], [False, False]]))


def test_block_energy_rows_sum_to_one_and_topmass_is_minimal():
    probs = attention_probs(rand(24, 4, seed=8) * 3, rand(24, 4, seed=9) * 3)
    energy = block_energy(probs, 8, 8)
    assert torch.allclose(energy.sum(-1), torch.ones(3, dtype=energy.dtype))
    for eps in (0.5, 0.9, 1.0):
        mask = topmass_block_mask(energy, eps)
        kept = (energy * mask).sum(-1)
        assert (kept >= eps - 1e-12).all()
        smallest_kept = torch.where(mask, energy, torch.inf).amin(-1)
        assert (kept - smallest_kept < eps).all()  # dropping any kept tile breaks eps


def test_sparse_output_error_identity_and_bound():
    q, k, v = rand(40, 5, seed=10) * 2, rand(40, 5, seed=11) * 2, rand(40, 3, seed=12)
    probs = attention_probs(q, k)
    mask = rand(40, 40, seed=13) > 0.3
    mask[torch.arange(40), torch.arange(40)] = True
    keep = (probs * mask).sum(-1, keepdim=True)
    o = probs @ v
    o_s = (probs * mask) @ v / keep
    o_c = (probs * ~mask) @ v / (1 - keep)
    assert torch.allclose(o - o_s, (1 - keep) * (o_c - o_s), atol=1e-12)
    bound = 2 * (1 - keep.squeeze(-1)) * v.norm(dim=-1).max()
    assert ((o - o_s).norm(dim=-1) <= bound + 1e-12).all()


def test_calibrated_mask_keeps_high_mass_on_held_out_prompts():
    pos = fourier_positions(8, 8, 16, 1.0)
    energies = [block_energy(attention_probs(*toy_qkv(pos, s)[:2]), 8, 8) for s in range(8)]
    mask = calibrate_block_mask(energies, 0.95, 0.5)
    assert mask.any(-1).all() and not mask.all()
    elem = expand_block_mask(mask, 8, 8, 64, 64)
    q, k, _ = toy_qkv(pos, 123)
    kept = (attention_probs(q, k) * elem).sum(-1)
    assert kept.mean() > 0.85


def test_asymmetric_condition_outputs_ignore_noisy_tokens():
    nx, nc, d = 12, 5, 4
    mask = asymmetric_mask(nx, nc)
    x, c = rand(nx, d, seed=14), rand(nc, d, seed=15)
    x2 = rand(nx, d, seed=16)  # a different denoising state
    out1 = dense_attention(torch.cat([x, c]), torch.cat([x, c]), torch.cat([x, c]), mask)
    out2 = dense_attention(torch.cat([x2, c]), torch.cat([x2, c]), torch.cat([x2, c]), mask)
    assert torch.allclose(out1[nx:], out2[nx:], atol=1e-12)
    assert not torch.allclose(out1[:nx], out2[:nx])
    assert int(mask.sum()) == nx * (nx + nc) + nc * nc


def test_flop_crossover_is_six_widths():
    width = 64
    assert attention_flops(6 * width, 6 * width, width) == block_linear_flops(6 * width, width)


@pytest.mark.parametrize("shift", [0, 1, 2])
def test_swin_roll_partition_equals_dense_window_mask(shift):
    h = w = 8
    q, k, v = rand(h, w, 6, seed=17), rand(h, w, 6, seed=18), rand(h, w, 6, seed=19)
    out = window_attention(q, k, v, 4, shift).reshape(h * w, 6)
    mask = window_mask(h, w, 4, shift)
    ref = dense_attention(q.reshape(-1, 6), k.reshape(-1, 6), v.reshape(-1, 6), mask)
    assert torch.allclose(out, ref, atol=1e-12)


def test_shifted_window_never_links_wrapped_tokens():
    mask = window_mask(8, 8, 4, 2)
    r = torch.arange(8).repeat_interleave(8)
    far = (r[:, None] - r[None, :]).abs() > 4
    assert not (mask & far).any()
    assert torch.equal(mask, mask.T)


def test_window_major_layout_turns_windows_into_full_tiles():
    mask = window_mask(8, 8, 4, 0)
    order = window_major_order(8, 8, 4)
    assert tile_counts(mask[order][:, order], 16) == (4, 0, 12)
    full, partial, _ = tile_counts(mask, 16)
    assert full == 0 and partial > 0


def test_swin_roll_is_the_layout_that_regroups_shifted_windows():
    mask = window_mask(8, 8, 4, 2)
    rolled = window_major_order(8, 8, 4, 2)
    unrolled = window_major_order(8, 8, 4, 0)
    _, partial_rolled, empty_rolled = tile_counts(mask[rolled][:, rolled], 16)
    _, partial_unrolled, _ = tile_counts(mask[unrolled][:, unrolled], 16)
    assert empty_rolled == 12  # only the 4 diagonal window tiles are touched
    assert partial_rolled < partial_unrolled


def test_flex_attention_matches_dense_and_tile_counts():
    result = flex_window_check(8, 4, 2, 16)
    if result is None:
        pytest.skip("FlexAttention not available")
    err, full, partial = result
    assert err < 1e-5
    assert (full, partial) == tile_counts(window_mask(8, 8, 4, 2), 16)[:2]

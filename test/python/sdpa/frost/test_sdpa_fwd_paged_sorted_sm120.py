# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM120 split paged THD attention with interleaved shared pages and changing bindings."""

import cudnn
import pytest
import torch

from determinism_utils import assert_bitwise
from frost_test_utils import requires_blackwell_geforce, requires_dsl

pytestmark = [pytest.mark.L0, requires_dsl, requires_blackwell_geforce]


def _origins(lengths, gaps):
    assert len(lengths) == len(gaps)
    starts, pos = [], 0
    for length, gap in zip(lengths, gaps):
        pos += gap
        starts.append(pos)
        pos += length
    return starts + [pos]


def _reference(q, k, v, tables, q_lengths, kv_lengths, q_starts, sinks, page):
    """FP64 bottom-right causal attention, with the sink in the normalizer."""
    h, d = q.shape[1:]
    kh = k.shape[1]
    outputs, stats = [], []
    for b, (nq, nk) in enumerate(zip(q_lengths, kv_lengths)):
        if not nq:
            outputs.append(None)
            stats.append(None)
            continue
        query = q[q_starts[b] : q_starts[b] + nq].double()
        n_pages = (nk + page - 1) // page
        pools = []
        for pool, table in zip((k, v), tables):
            ids = table[b, :n_pages].long()
            rows = pool.index_select(0, ids).transpose(1, 2).reshape(-1, kh, d)[:nk]
            pools.append(rows.double().repeat_interleave(h // kh, dim=1))
        keys, values = pools
        scores = torch.einsum("qhd,khd->hqk", query, keys) * d**-0.5
        diagonal = torch.arange(nq)[:, None] + nk - nq
        scores.masked_fill_(torch.arange(nk)[None, :] > diagonal, -torch.inf)
        scores = torch.cat((scores, sinks.double().view(h, 1, 1).expand(h, nq, 1)), dim=-1)
        weights = scores.softmax(dim=-1)[..., :nk]
        outputs.append(torch.einsum("hqk,khd->qhd", weights, values))
        stats.append(scores.logsumexp(dim=-1).T)
    return outputs, stats


def _split_bounds(length, tile, splits):
    tiles = (length + tile - 1) // tile
    per, rem = divmod(tiles, splits)
    return [(i * per + min(i, rem), (i + 1) * per + min(i + 1, rem)) for i in range(splits)]


def _check_interleaved_fixture(q_lengths, kv_lengths, groups, tile_m, tile_n, q_per_kv, splits):
    # Confirm that original neighbors come from different groups, while each
    # group has nonadjacent requests with identical, fully visible splits.
    tile_tokens = tile_m // q_per_kv
    order = sorted(range(len(groups)), key=lambda i: (kv_lengths[i] + tile_n - 1) // tile_n)
    assert all(0 < nq <= tile_tokens for nq in q_lengths)
    assert all(a != b for a, b in zip(groups, groups[1:]))
    for a, b in ((0, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 7)):
        assert groups[a] == groups[b] and order.index(b) == order.index(a) + 1
        a_bounds = _split_bounds(kv_lengths[a], tile_n, splits)
        b_bounds = _split_bounds(kv_lengths[b], tile_n, splits)
        visible_matches = [
            (lo, hi)
            for (lo, hi), other in zip(a_bounds, b_bounds)
            if (lo, hi) == other and hi > lo and hi * tile_n <= min(kv_lengths[a], kv_lengths[b]) - tile_tokens
        ]
        assert len(visible_matches) >= splits - 1


def test_frost_sm120_paged_thd_split_sorted_capture(cudnn_handle):
    """Reorder shared requests, remap K/V independently, and replay with changed lengths and origins."""
    from cudnn.engines.manifest import engines_for
    from cudnn.sdpa.fwd.engines import SdpaFwdKnobs

    b, h, kh, d, page = 8, 8, 2, 128, 16
    max_q, pages, tile_m, tile_n, splits = 33, 72, 64, 64, 4
    capacity, shared_groups = b * max_q, 2
    rng = torch.Generator().manual_seed(71391)
    q_cpu = torch.randn(capacity, h, d, generator=rng).bfloat16()
    pool_cpu = [(torch.randn((shared_groups + b) * pages, kh, page, d, generator=rng) * 0.5).bfloat16() for _ in range(2)]
    common = [torch.randperm(shared_groups * pages, generator=rng).int().view(shared_groups, pages) for _ in range(2)]
    sink_cpu = torch.linspace(-3.0, 3.0, h)

    q = q_cpu.cuda()
    k, v = (pool.cuda() for pool in pool_cpu)
    o = torch.empty_like(q)
    stats = torch.empty(capacity, h, device="cuda", dtype=torch.float32)
    sinks = sink_cpu.cuda()
    ql = torch.empty((b, 1, 1, 1), dtype=torch.int32, device="cuda")
    kl = torch.empty_like(ql)
    kt = torch.empty((b, 1, pages, 1), dtype=torch.int32, device="cuda")
    vt_storage = torch.full((b, 1, pages * 2, 1), -1, dtype=torch.int32, device="cuda")
    vt = vt_storage[:, :, ::2, :]
    qoff = torch.empty((b + 1, 1, 1, 1), dtype=torch.int64, device="cuda")
    ooff, soff = torch.empty_like(qoff), torch.empty_like(qoff)

    def install(q_lengths, kv_lengths, groups, gaps, mode="shared", changed=None, new_q=False):
        q_starts, o_starts, s_starts = (_origins(q_lengths, gap) for gap in gaps)
        assert max(q_starts[-1], o_starts[-1], s_starts[-1]) <= capacity
        q_source = -q_cpu if new_q else q_cpu
        current_sinks = sink_cpu * 0.5 if new_q else sink_cpu
        pools = [pool.clone() for pool in pool_cpu]
        tables = [table[groups].clone() for table in common]
        if mode == "clones":
            for which in range(2):
                for request in range(b):
                    ids = torch.arange(pages, dtype=torch.int64) + (shared_groups + request) * pages
                    pools[which][ids] = pools[which].index_select(0, tables[which][request].long())
                    tables[which][request] = ids.int()
        elif mode == "faults":
            for which, request, col in ((0, 2, 41), (1, 4, 11), (0, 5, 54)):
                private = (shared_groups + request) * pages + col
                pools[which][private].copy_(pools[which][int(tables[which][request, col])])
                if changed == "k" and which == 0:
                    pools[which][private, 0].copy_(q_source[q_starts[request], 0] * 2.5)
                if changed == "v" and which == 1:
                    pools[which][private].add_(8.0)
                tables[which][request, col] = private
        else:
            assert mode == "shared" and changed is None

        q.copy_(q_source)
        k.copy_(pools[0])
        v.copy_(pools[1])
        sinks.copy_(current_sinks)
        ql.copy_(torch.tensor(q_lengths, dtype=torch.int32).view_as(ql))
        kl.copy_(torch.tensor(kv_lengths, dtype=torch.int32).view_as(kl))
        kt.copy_(tables[0].view_as(kt))
        vt.copy_(tables[1].view_as(vt))
        for dest, starts, stride in ((qoff, q_starts, h * d), (ooff, o_starts, h * d), (soff, s_starts, h)):
            dest.copy_(torch.tensor(starts, dtype=torch.int64).mul_(stride).view_as(dest))
        expected = _reference(q_source, *pools, tables, q_lengths, kv_lengths, q_starts, current_sinks, page)
        return expected, o_starts, s_starts

    gaps = ([2, 0, 0, 0, 0, 0, 0, 0], [1, 0, 4, 0, 5, 0, 0, 0], [3, 4, 0, 1, 0, 0, 2, 0])
    q_lengths = [7, 5, 6, 4, 5, 6, 3, 8]
    kv_lengths = [1033, 1097, 1051, 1127, 1060, 1106, 1042, 1113]
    groups = [0, 1, 0, 1, 0, 1, 0, 1]
    _check_interleaved_fixture(q_lengths, kv_lengths, groups, tile_m, tile_n, h // kh, splits)
    install(q_lengths, kv_lengths, groups, gaps)
    handle = cudnn_handle
    stream = torch.cuda.ExternalStream(cudnn.get_stream(handle))
    capture = torch.cuda.CUDAGraph()
    try:
        current = torch.cuda.current_stream()
        bf, fp = cudnn.data_type.BFLOAT16, cudnn.data_type.FLOAT
        g = cudnn.pygraph(io_data_type=bf, intermediate_data_type=fp, compute_data_type=fp, handle=handle)
        dims = [b, h, max_q, d]
        strides = [max_q * h * d, d, h * d, 1]
        qd = g.tensor(dim=dims, stride=strides, data_type=bf, name="q")
        qod, ood, sod = (g.tensor_like(x, name=name) for x, name in ((qoff, "q_origin"), (ooff, "o_origin"), (soff, "stats_origin")))
        qd.set_ragged_offset(qod)
        kd, vd, ktd, vtd, qld, kld = (g.tensor_like(x, name=name) for x, name in ((k, "k"), (v, "v"), (kt, "kt"), (vt, "vt"), (ql, "ql"), (kl, "kl")))
        sd = g.tensor(dim=[1, h, 1, 1], stride=[h, 1, 1, 1], data_type=fp, name="sinks")
        od, lse = g.sdpa(
            q=qd,
            k=kd,
            v=vd,
            attn_scale=d**-0.5,
            generate_stats=True,
            use_causal_mask_bottom_right=True,
            use_padding_mask=True,
            seq_len_q=qld,
            seq_len_kv=kld,
            sink_token=sd,
            paged_attention_k_table=ktd,
            paged_attention_v_table=vtd,
            paged_attention_max_seq_len_kv=pages * page,
        )
        od.set_output(True).set_dim(dims).set_stride(strides).set_data_type(bf).set_ragged_offset(ood)
        lse.set_output(True).set_dim([b, h, max_q, 1]).set_stride([max_q * h, 1, h, 1]).set_data_type(fp).set_ragged_offset(sod)
        pack = dict(zip((qd, kd, vd, ktd, vtd, qld, kld, sd, qod, ood, sod, od, lse), (q, k, v, kt, vt, ql, kl, sinks, qoff, ooff, soff, o, stats)))
        g.validate()
        g.build_operation_graph()
        engine = next(e for e in engines_for(g) if e.name == "sdpa_fwd_sm120_f16_general")
        knobs = SdpaFwdKnobs(cga=1, tile_m=tile_m, tile_n=tile_n, split_kv=splits, sched_policy=0, pack_gqa=True)
        g.create_execution_plan(engine.engine_id, knobs)
        g.select_plan(len(g.plans) - 1)
        g.check_support()
        g.build_plans()
        assert g.selected_engine is not None and g.selected_engine.name == engine.name
        workspace = torch.empty(g.get_workspace_size(), dtype=torch.uint8, device="cuda")

        def check(state, lengths):
            (expected_o, expected_stats), o_starts, s_starts = state
            observed_o, observed_stats = o.cpu(), stats.cpu()
            live_o, live_stats = torch.zeros(capacity, dtype=torch.bool), torch.zeros(capacity, dtype=torch.bool)
            outputs, lses = [], []
            for i, nq in enumerate(lengths):
                if not nq:
                    continue
                oi, si = slice(o_starts[i], o_starts[i] + nq), slice(s_starts[i], s_starts[i] + nq)
                live_o[oi], live_stats[si] = True, True
                actual_o, actual_stats = observed_o[oi], observed_stats[si]
                torch.testing.assert_close(actual_o.double(), expected_o[i], atol=0.003, rtol=0.02)
                torch.testing.assert_close(actual_stats.double(), expected_stats[i], atol=0.0006, rtol=0.0003)
                outputs.append(actual_o)
                lses.append(actual_stats)
            assert (observed_o[~live_o] == 123).all(), "O wrote into a gap"
            assert (observed_stats[~live_stats] == 777).all(), "Stats wrote into a gap"
            return {"o": torch.cat(outputs), "stats": torch.cat(lses)}

        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            g.execute(pack, workspace, handle=handle)
        stream.synchronize()
        with torch.cuda.graph(capture, stream=stream):
            g.execute(pack, workspace, handle=handle)
        current.wait_stream(stream)

        cases = [
            ("shared", None),
            ("clones", None),
            ("faults", None),
            ("faults", "k"),
            ("faults", "v"),
        ]
        baseline = None
        shared_claims = None
        for mode, changed in cases:
            state = install(q_lengths, kv_lengths, groups, gaps, mode, changed)
            results = []
            for _ in range(2):
                o.fill_(123)
                stats.fill_(777)
                workspace.fill_(0x5B)
                capture.replay()
                results.append(check(state, q_lengths))
            assert_bitwise(results[1], results[0], "CUDA graph replay")
            # The persistent grid starts its claim counter at the same CTA
            # count on every replay. Its final value advances once per unit.
            # Cloning the pages keeps all values but removes physical sharing.
            claims = int(workspace.view(torch.int32)[4 * b + 3])
            if mode == "clones":
                assert claims > shared_claims, "shared pages did not reduce the number of claimed units"
            if baseline is None:
                shared_claims = claims
                baseline = results[0]
            elif changed is None:
                assert_bitwise(results[0], baseline, "shared versus physically distinct identical pages")
            else:
                assert not torch.equal(results[0]["o"], baseline["o"]), f"{changed} changes must affect O"
                if changed == "v":
                    assert_bitwise({"stats": results[0]["stats"]}, {"stats": baseline["stats"]}, "V leaves stats unchanged")

        new_q_lengths = [1, 8, 0, 5, 6, 2, 19, 3]
        new_kv_lengths = [1091, 1027, 1099, 1043, 1121, 1050, 1109, 1061]
        new_groups = [1, 0, 1, 0, 1, 0, 1, 0]
        new_gaps = ([1, 0, 0, 0, 2, 0, 0, 0], gaps[2], gaps[1])
        state = install(new_q_lengths, new_kv_lengths, new_groups, new_gaps, new_q=True)
        results = []
        for _ in range(2):
            o.fill_(123)
            stats.fill_(777)
            workspace.fill_(0x5B)
            capture.replay()
            results.append(check(state, new_q_lengths))
        assert_bitwise(results[1], results[0], "changed metadata replay")
    finally:
        capture.reset()

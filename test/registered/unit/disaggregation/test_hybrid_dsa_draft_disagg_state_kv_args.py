"""The EAGLE/NEXTN draft's DSA index cache and kpool tail of a hybrid DSA pool
(e.g. GLM-5.3-Flash) register behind the target's, in the same components."""

import json
import unittest
from types import SimpleNamespace

from sglang.srt.disaggregation.base.conn import KVArgs, StateType
from sglang.srt.disaggregation.utils import (
    check_spec_ring_layout,
    draft_kv_ring_row_pairs,
    get_spec_ring_layout,
    setup_state_kv_args,
    state_wire,
)
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, HybridLinearKVPool
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

NUM_LAYERS = 45


def _dsa_pool(tag, layers):
    pool = object.__new__(DSATokenToKVPool)
    pool.use_dsa = True
    pool.layer_num = layers
    pool.index_kpool = 4
    pool.kpool_use_compress = True
    pool.index = [f"{tag}I{i}" for i in range(layers)]
    pool.tails = [f"{tag}TK{i}" for i in range(layers)] + [
        f"{tag}TS{i}" for i in range(layers)
    ]
    pool.get_state_buf_infos = lambda: (
        list(pool.index),
        [4096] * layers,
        [256] * layers,
    )
    pool.get_compress_tail_buf_infos = lambda: (
        list(pool.tails),
        [640] * len(pool.tails),
        [64] * len(pool.tails),
    )
    return pool


def _hybrid_pool(full_kv_pool, use_dsa=True):
    pool = object.__new__(HybridLinearKVPool)
    pool.use_dsa = use_dsa
    pool.full_kv_pool = full_kv_pool
    pool.layer_router = SimpleNamespace(
        sub_pool=lambda kind: None, wrapped_view=lambda: full_kv_pool
    )
    pool.get_state_buf_infos = lambda: (["mamba"], [8], [9])
    pool.get_state_dim_per_tensor = lambda: [1]
    pool.get_state_conv_shard_groups = lambda: [None]
    pool.get_state_slice_outer_counts = lambda: [1]
    pool.get_state_layer_ids = lambda: [0]
    return pool


class TestHybridDsaDraftDisaggStateKvArgs(CustomTestCase):
    def setUp(self):
        self.target_dsa = _dsa_pool("t", 11)
        self.target = _hybrid_pool(self.target_dsa)

    def _run(self, draft):
        allocator = SimpleNamespace(
            storage=None, state=None, get_kvcache=lambda: self.target
        )
        storage = StaticKVStorage(
            None,
            allocator,
            draft_token_to_kv_pool=draft,
            num_hidden_layers=NUM_LAYERS,
        )
        kv_args = KVArgs()
        setup_state_kv_args(
            kv_args, storage, draft_token_to_kv_pool=draft, total_kv_layers=NUM_LAYERS
        )
        return kv_args

    def test_draft_entries_follow_the_targets_in_the_same_components(self):
        draft = _dsa_pool("d", 1)
        kv_args = self._run(draft)
        self.assertEqual(
            kv_args.state_types, [StateType.MAMBA, StateType.DSA, StateType.DSA_TAIL]
        )
        self.assertEqual(kv_args.state_data_ptrs[1], self.target_dsa.index + ["dI0"])
        self.assertEqual(kv_args.state_item_lens[1], [256] * 12)
        self.assertEqual(
            kv_args.state_data_ptrs[2], self.target_dsa.tails + ["dTK0", "dTS0"]
        )
        self.assertEqual(kv_args.state_item_lens[2], [64] * 24)
        # Set for every pool: a PP stage's MHA sender reads it to place V.
        self.assertEqual(kv_args.hidden_kv_layers, NUM_LAYERS)

    def test_corrector_window_then_draft_ring_follow_the_storage(self):
        allocator = SimpleNamespace(
            storage=None, state=None, get_kvcache=lambda: self.target
        )
        storage = StaticKVStorage(None, allocator, num_hidden_layers=NUM_LAYERS)
        ring = SimpleNamespace(
            paged=False,
            rows_per_req=131,
            window_left=1023,
            ring_buf_infos=lambda: (["ring"], [64], [8]),
            floor_buf_infos=lambda: (["ring_floor"], [16], [4]),
        )
        corrector = SimpleNamespace(
            ring=SimpleNamespace(rows_per_req=32),
            buf_infos=lambda: (["window"], [128], [32]),
            floor_buf_infos=lambda: (["window_floor"], [16], [4]),
        )
        tail = [
            StateType.CORRECTOR_RING,
            StateType.REQUEST_ROW,
            StateType.DRAFT_RING,
            StateType.REQUEST_ROW,
        ]
        for kwargs, ptrs in (
            (
                dict(draft_kv_ring=ring, corrector_context=corrector),
                [["window"], ["window_floor"], ["ring"], ["ring_floor"]],
            ),
            (dict(empty_draft_kv_ring=True, empty_corrector_context=True), [[]] * 4),
        ):
            kv_args = KVArgs()
            setup_state_kv_args(kv_args, storage, total_kv_layers=NUM_LAYERS, **kwargs)
            self.assertEqual(kv_args.state_types[-4:], tail)
            self.assertEqual(kv_args.state_data_ptrs[-4:], ptrs)
            self.assertNotIn(StateType.CORRECTOR_RING, kv_args.state_types[:-4])

    def _ring_kv_args(
        self,
        *,
        paged: bool = True,
        rows_per_req: int = 2176,
        window_left: int = 2047,
        empty_draft: bool = False,
        corrector_window: int | None = None,
        empty_corrector: bool = False,
    ):
        allocator = SimpleNamespace(
            storage=None, state=None, get_kvcache=lambda: self.target
        )
        storage = StaticKVStorage(None, allocator, num_hidden_layers=NUM_LAYERS)
        ring = (
            None
            if empty_draft
            else SimpleNamespace(
                paged=paged,
                rows_per_req=rows_per_req,
                window_left=window_left,
                ring_buf_infos=lambda: (["ring"], [64], [8]),
                floor_buf_infos=lambda: (["ring_floor"], [16], [4]),
            )
        )
        corrector = (
            None
            if corrector_window is None
            else SimpleNamespace(
                ring=SimpleNamespace(rows_per_req=corrector_window),
                buf_infos=lambda: (["window"], [128], [32]),
                floor_buf_infos=lambda: (["window_floor"], [16], [4]),
            )
        )
        kv_args = KVArgs()
        setup_state_kv_args(
            kv_args,
            storage,
            total_kv_layers=NUM_LAYERS,
            draft_kv_ring=ring,
            empty_draft_kv_ring=empty_draft,
            corrector_context=corrector,
            empty_corrector_context=empty_corrector,
        )
        layout = get_spec_ring_layout(kv_args)
        # Round-trip through JSON as the HTTP bootstrap route does.
        return kv_args, json.loads(json.dumps(layout)) if layout is not None else None

    def test_spec_ring_layout_handshake(self):
        paged_args, paged_a = self._ring_kv_args(
            paged=True, rows_per_req=2176, window_left=2047
        )
        _, paged_b = self._ring_kv_args(paged=True, rows_per_req=2240, window_left=2047)
        _, mla_dcp1 = self._ring_kv_args(
            paged=False, rows_per_req=1033, window_left=1023
        )
        _, mla_dcp8 = self._ring_kv_args(
            paged=False, rows_per_req=131, window_left=1023
        )
        _, mla_other = self._ring_kv_args(
            paged=False, rows_per_req=521, window_left=511
        )
        empty_args, empty_layout = self._ring_kv_args(
            empty_draft=True, empty_corrector=True
        )

        # state_wire keeps 2-element ring entries for new-prefill -> old-decode
        # rolling upgrades; ring geometry travels in optional spec_ring_layout.
        self.assertEqual(
            state_wire(paged_args)[-2:],
            [["draft_ring", None], ["request_row", None]],
        )
        self.assertEqual(paged_a, {"draft_ring": {"paged": True, "rows_per_req": 2176}})
        self.assertEqual(
            mla_dcp1, {"draft_ring": {"paged": False, "window_left": 1023}}
        )
        self.assertIsNone(empty_layout)
        self.assertIsNone(empty_args.draft_kv_ring_rows_per_req)
        self.assertIsNone(empty_args.corrector_ring_window)

        # Matching paged rows_per_req, unpaged MLA across DCP sizes, and None
        # (draftless PP stage or legacy peer) all pass.
        check_spec_ring_layout(paged_a, paged_a)
        check_spec_ring_layout(mla_dcp1, mla_dcp8)
        check_spec_ring_layout(None, paged_a)
        check_spec_ring_layout(paged_a, None)

        # Paged rows_per_req mismatch (either direction), paged vs unpaged, and
        # unpaged window_left mismatch are all refused at handshake.
        for prefill, decode in (
            (paged_a, paged_b),
            (paged_b, paged_a),
            (paged_a, mla_dcp1),
            (mla_dcp1, paged_a),
            (mla_dcp1, mla_other),
            (mla_other, mla_dcp1),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "Speculative ring layout mismatch"
            ):
                check_spec_ring_layout(prefill, decode)

        _, corr_32 = self._ring_kv_args(
            paged=False, rows_per_req=131, window_left=1023, corrector_window=32
        )
        _, corr_16 = self._ring_kv_args(
            paged=False, rows_per_req=131, window_left=1023, corrector_window=16
        )
        check_spec_ring_layout(corr_32, corr_32)
        for prefill, decode in ((corr_32, corr_16), (corr_16, corr_32)):
            with self.assertRaisesRegex(
                RuntimeError, "Speculative ring layout mismatch"
            ):
                check_spec_ring_layout(prefill, decode)

    def test_draft_kv_ring_row_pairs_rejects_mismatched_lengths(self):
        self.assertEqual(draft_kv_ring_row_pairs([0, 2, 3], [4, 5, 0]), ([2], [5]))
        with self.assertRaisesRegex(ValueError, "length mismatch"):
            draft_kv_ring_row_pairs([1, 2, 3], [4, 5])


if __name__ == "__main__":
    unittest.main()

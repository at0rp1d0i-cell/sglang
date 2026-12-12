"""Custom metadata must stay fresh without adding work to default DSA replay."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from sglang.srt.layers.attention import dsa_backend
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

DSA = dsa_backend.DeepseekSparseAttnBackend


@pytest.mark.parametrize("multistep", [False, True])
def test_custom_metadata_is_never_frozen_in_glue_graph(multistep):
    from sglang.srt.model_executor.runner.metadata_glue_graph import MetadataGlueGraph

    class CustomDSA(DSA):
        def init_kernel_metadata(self, batch):
            self.observed.append(list(batch.requests))

        def init_forward_metadata_out_graph(self, batch):
            self.init_kernel_metadata(batch)

    child = CustomDSA.__new__(CustomDSA)
    child.observed = []
    backend = (
        SimpleNamespace(
            requires_eager_metadata=False,
            requires_eager_metadata_for=lambda mode: False,
            attn_backend_list=[child],
            init_forward_metadata_out_graph=child.init_forward_metadata_out_graph,
        )
        if multistep
        else child
    )
    glue = MetadataGlueGraph("cpu")
    for requests in ([2, 0], [1, 3], [3, 2], [0, 1]):
        glue.run(backend, SimpleNamespace(requests=requests, forward_mode=None), (2,))
    assert child.observed == [[2, 0], [1, 3], [3, 2], [0, 1]]
    assert glue.disabled
    assert not glue.is_captured((2,))
    assert not DSA.__new__(DSA).requires_eager_metadata


@pytest.mark.parametrize(
    ("adaptive", "cfg_data", "draft_tokens", "max_reqs", "capture_rows", "expected"),
    [
        # DEFAULT_ADAPTIVE_CONFIG: R=2048, graph_max_bs=256 -> 2048 (not 2048*8=16384).
        (True, None, 4, 2048, 2048, 2048),
        # R=512, graph_max_bs=256 -> capture_max_rows=2048 protects steps=7 capture.
        (True, None, 4, 512, 2048, 2048),
        # Single full-width tier with low startup (steps=1, draft_tokens=2), CG off.
        (True, {"1": {"candidate_steps": [1, 7]}}, 2, 12, None, 96),
        # b_0 > R clamps to slot 0 (_find_closest_bs); b_1 > R is skipped.
        (
            True,
            {"16": {"candidate_steps": [1, 7]}, "32": {"candidate_steps": [0]}},
            2,
            4,
            None,
            32,
        ),
        # Non-adaptive and non-speculative paths keep the original formula unchanged.
        (False, None, 4, 10, None, 40),
        (False, None, None, 0, None, 1),
    ],
)
def test_dcp_sharded_topk_max_rows_bound(
    tmp_path, adaptive, cfg_data, draft_tokens, max_reqs, capture_rows, expected
):
    from sglang.srt.model_executor.cuda_graph_config import (
        Backend,
        CudaGraphConfig,
        PhaseConfig,
    )
    from sglang.srt.runtime_context import get_context

    cfg_path = None
    if cfg_data is not None:
        cfg_file = tmp_path / "adaptive.json"
        cfg_file.write_text(json.dumps(cfg_data))
        cfg_path = str(cfg_file)
    cg_backend = Backend.DISABLED if capture_rows is None else Backend.FULL
    args = {
        "speculative_adaptive": adaptive,
        "speculative_adaptive_config": cfg_path,
        "cuda_graph_config": CudaGraphConfig(decode=PhaseConfig(backend=cg_backend)),
    }
    if draft_tokens is not None:
        args.update(
            speculative_algorithm="EAGLE", speculative_num_draft_tokens=draft_tokens
        )
    runner = SimpleNamespace(
        max_running_requests=max_reqs,
        max_decode_logits_rows=MagicMock(
            return_value=capture_rows if capture_rows is not None else 999999
        ),
    )
    backend = DSA.__new__(DSA)
    backend.speculative_num_draft_tokens = draft_tokens
    backend.dsa_index_topk = 2048
    backend.physical_page_size = 64
    backend.max_kv_len = 8192
    with (
        get_context().override_server_args(**args),
        patch.object(dsa_backend, "init_dcp_topk_merge", return_value=False) as merge,
        patch.object(dsa_backend, "init_dcp_candidate_all_gather") as gather,
        patch.object(dsa_backend, "init_dcp_fused_topk") as fused,
        patch.object(dsa_backend, "_IS_GFX95", False),
        dsa_backend.envs.SGLANG_ENABLE_DSA_DCP_FUSED_TOPK.override(True),
    ):
        backend._init_dcp_sharded_topk(runner)
    merge.assert_called_once_with(expected, 2048)
    gather.assert_called_once_with(expected, 2048)
    fused.assert_called_once_with(expected, 2048, 64, 8192)
    if capture_rows is None:
        runner.max_decode_logits_rows.assert_not_called()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

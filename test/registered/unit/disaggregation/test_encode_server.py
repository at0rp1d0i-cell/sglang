import asyncio
import concurrent.futures
import contextlib
import pickle
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import grpc
import numpy as np
import torch

import sglang.srt.disaggregation.encoder.server as encoder_server
from sglang.encoder.v1 import encoder_pb2
from sglang.srt.disaggregation.encoder import runtime as encoder_runtime
from sglang.srt.disaggregation.encoder.grpc_server import SGLangEncoderServer
from sglang.srt.disaggregation.encoder.preprocessor import (
    EncoderPreprocessor,
    EncoderPreprocessResult,
)
from sglang.srt.disaggregation.encoder.receiver import EmbeddingData
from sglang.srt.disaggregation.encoder.runtime import (
    _DP_RELEASE_AFTER_ENCODE,
    DPDispatcher,
    EncoderScheduler,
    _retire_abandoned_encode,
    validate_encode_request,
)
from sglang.srt.disaggregation.encoder.server import (
    BadRequestError,
    EncodeContext,
    EncoderMetaRegistry,
    InternalError,
    MMEncoder,
    MMError,
    meta_registry,
)
from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
    MooncakeTransferEngine,
)
from sglang.srt.managers.io_struct import unwrap_from_pickle
from sglang.srt.mem_cache.multimodal_cache import MultiModalStaticCache
from sglang.srt.multimodal.modality import Modality
from sglang.srt.utils.serialization import safe_pickle_loads
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestEncoderDPErrorHandling(CustomTestCase):
    @staticmethod
    async def _run_registration_error(error):
        encoder = SimpleNamespace(
            register_embedding_destinations=AsyncMock(side_effect=error)
        )
        send = AsyncMock()
        request = {
            "req_id": "req",
            "receive_count": 1,
            "receive_url": "tcp://127.0.0.1:1",
        }
        with patch.object(encoder_runtime, "async_sock_send", send):
            await encoder_runtime._dp_worker_handle_request(
                encoder,
                None,
                object(),
                asyncio.Lock(),
                0,
                request,
                "register_destinations",
            )
        return unwrap_from_pickle(send.await_args.args[1])

    def test_worker_reports_third_party_exception_with_callable_code(self):
        class RpcLikeError(Exception):
            def code(self):
                return "INTERNAL"

        envelope = asyncio.run(
            self._run_registration_error(RpcLikeError("registration failed"))
        )
        self.assertEqual(envelope["_error"], "registration failed")
        self.assertEqual(envelope["_error_code"], 500)

    def test_worker_preserves_mm_error_status(self):
        envelope = asyncio.run(
            self._run_registration_error(MMError("bad destination", code=400))
        )
        self.assertEqual(envelope["_error_code"], 400)

    def test_dispatcher_drops_malformed_result_without_stopping_listener(self):
        async def run():
            dispatcher = encoder_runtime.DPDispatcher(
                dp_size=1,
                dispatch_sockets=[object()],
                release_sockets=[object()],
                result_socket=object(),
                worker_processes=[],
            )
            future = asyncio.get_running_loop().create_future()
            dispatcher.pending_futures[0]["req"] = future
            dispatcher.req_id_to_rank["req"] = 0
            valid = {"req_id": "req", "_dp_type": "encode", "content": None}
            recv = AsyncMock(
                side_effect=[
                    ["not", "an", "envelope"],
                    valid,
                    asyncio.CancelledError(),
                ]
            )

            with patch.object(encoder_runtime, "async_sock_recv", recv):
                listener = asyncio.create_task(dispatcher._result_listener())
                await asyncio.wait_for(future, timeout=1)
                listener.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await listener

            self.assertEqual(future.result(), valid)

        asyncio.run(run())


class TestVideoDecoderCleanup(CustomTestCase):
    def test_a_failed_qwen_decode_still_closes_the_reader(self):
        preprocessor = EncoderPreprocessor.__new__(EncoderPreprocessor)
        preprocessor.model_type = "qwen3_vl"
        preprocessor.vision_config = {}
        reader = SimpleNamespace(close=Mock())
        loaded = concurrent.futures.Future()
        loaded.set_result(reader)
        preprocessor._submit_data_loading_tasks = lambda items, modalities: (
            [loaded],
            None,
        )

        async def failing_preprocess(video, video_config):
            raise RuntimeError("decode failed")

        with patch(
            "sglang.srt.disaggregation.encoder.preprocessor.preprocess_video",
            failing_preprocess,
        ):
            with self.assertRaises(RuntimeError):
                asyncio.run(preprocessor._flatten_and_load_videos([reader]))
        reader.close.assert_called_once_with()


class TestEncodeRequestInputEdges(CustomTestCase):
    def test_scalar_hashes_are_rejected_before_dispatch(self):
        request = {
            "req_id": "r",
            "modality": "image",
            "mm_items": ["x"],
            "num_parts": 1,
            "part_idx": 0,
            "hashes": 5,
        }
        self.assertIsNotNone(validate_encode_request(request))

    def test_nested_empty_mm_items_are_rejected_before_dispatch(self):
        request = {
            "req_id": "r",
            "modality": "image",
            "mm_items": [[]],
            "num_parts": 1,
            "part_idx": 0,
        }
        self.assertIsNotNone(validate_encode_request(request))


class TestGrpcSend(CustomTestCase):
    def test_send_without_a_staged_embedding_reports_an_error(self):
        servicer = SGLangEncoderServer.__new__(SGLangEncoderServer)
        servicer.encoder = SimpleNamespace(
            send=AsyncMock(return_value=False), release_request=AsyncMock()
        )
        context = Mock()
        request = encoder_pb2.SendRequest(
            req_id="r", prefill_host="h", embedding_port=1
        )

        asyncio.run(servicer.Send(request, context))

        context.set_code.assert_called_once_with(grpc.StatusCode.INTERNAL)
        servicer.encoder.release_request.assert_not_called()


class TestEncoderCacheIdentity(CustomTestCase):
    def test_direct_embedding_reuses_combined_identity(self):
        """A prefix-cache hit returns the embedding without re-encoding or rebuilding its key."""

        async def run():
            encoder = MMEncoder.__new__(MMEncoder)
            encoder.model_type = "qwen3_vl"
            encoder.cache_namespace = "sha256:" + "12" * 32
            encoder.preprocessor = EncoderPreprocessor.__new__(EncoderPreprocessor)
            encoder.preprocessor.model_type = encoder.model_type
            encoder.mm_cache = MultiModalStaticCache(4096)
            encoder.mm_cache_lock = asyncio.Lock()
            features = torch.arange(32, dtype=torch.float32).reshape(16, 2)
            grids = torch.tensor([[1, 2, 4], [1, 4, 2]])
            expected = torch.arange(8, dtype=torch.float32).reshape(4, 2)
            forward = Mock(return_value=expected)
            ctx = EncodeContext(
                req_id="cache-key-test",
                modality=Modality.IMAGE,
                preprocess_result=EncoderPreprocessResult(
                    mm_inputs={"pixel_values": features, "image_grid_thw": grids},
                    grid_thw=grids,
                    token_counts=[2, 2],
                ),
                get_feature_fn=forward,
                mm_feature=features,
                num_items=2,
                items_per_req=[2],
                aux_data={},
                str_mm_hashes=None,
                use_global_cache=False,
                is_health_check=False,
            )
            with patch.object(
                MultiModalStaticCache,
                "combine_hashes",
                wraps=MultiModalStaticCache.combine_hashes,
            ) as combine:
                for _ in range(2):
                    actual = await encoder._compute_direct_embedding(
                        ctx, keep_on_gpu=False
                    )
                    torch.testing.assert_close(actual, expected)
                self.assertEqual(combine.call_count, 2)
            forward.assert_called_once()
            self.assertEqual(len(encoder.mm_cache), 1)

        from sglang.srt.runtime_context import get_context

        override = get_context().override_server_args(enable_prefix_mm_cache=True)
        override.install()
        try:
            asyncio.run(run())
        finally:
            override.restore()

    def test_grid_content_and_namespace_identify_each_embedding(self):
        encoder = MMEncoder.__new__(MMEncoder)
        encoder.model_type = "qwen3_vl"
        encoder.cache_namespace = "sha256:" + "12" * 32
        encoder.preprocessor = EncoderPreprocessor.__new__(EncoderPreprocessor)
        encoder.preprocessor.model_type = encoder.model_type
        features = torch.zeros(16, 2)
        grids = torch.tensor([[1, 2, 4], [1, 4, 2]])
        result = EncoderPreprocessResult(
            mm_inputs={"pixel_values": features, "image_grid_thw": grids},
            grid_thw=grids,
            token_counts=[2, 2],
        )

        def keys():
            return encoder._calculate_hashes_from_features(
                features, result, Modality.IMAGE
            )

        original = keys()
        self.assertEqual([len(key) for key in original], [32, 32])
        self.assertNotEqual(original[0], original[1])
        self.assertEqual(original, keys())
        features[-1] = 1
        changed = keys()
        self.assertEqual(original[0], changed[0])
        self.assertNotEqual(original[1], changed[1])
        encoder.cache_namespace = "sha256:" + "34" * 32
        self.assertTrue(all(a != b for a, b in zip(changed, keys())))


class TestEncoderMetaRegistry(CustomTestCase):
    def test_stale_releases_do_not_block_each_other(self):
        async def run():
            registry = EncoderMetaRegistry(wait_timeout=1, sweep_timeout=1)
            blocked_started = asyncio.Event()
            unblock = asyncio.Event()
            fast_released = asyncio.Event()

            async def release(req_id):
                if req_id == "blocked":
                    blocked_started.set()
                    await unblock.wait()
                else:
                    fast_released.set()

            registry.on_release = release
            registry._pending_at.update(blocked=0, fast=0)

            blocked_task = registry._schedule_stale_release("blocked")
            await asyncio.wait_for(blocked_started.wait(), timeout=1)
            fast_task = registry._schedule_stale_release("fast")
            await asyncio.wait_for(fast_released.wait(), timeout=1)
            await fast_task

            self.assertIn("blocked", registry._pending_at)
            self.assertNotIn("fast", registry._pending_at)

            unblock.set()
            await blocked_task
            self.assertNotIn("blocked", registry._pending_at)

        asyncio.run(run())

    def test_failed_stale_release_is_retried(self):
        async def run():
            registry = EncoderMetaRegistry(wait_timeout=1, sweep_timeout=1)
            attempts = 0

            async def release(_req_id):
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    raise RuntimeError("transient cleanup failure")

            registry.on_release = release
            registry._pending_at["req"] = 0

            await registry._release_stale("req")
            self.assertIn("req", registry._pending_at)
            retry_at = registry._pending_at["req"]
            self.assertGreater(retry_at, 0)

            await registry._release_stale("req")
            self.assertNotIn("req", registry._pending_at)
            self.assertEqual(attempts, 2)

        asyncio.run(run())

    def test_send_retries_do_not_release_before_all_destinations_finish(self):
        async def run():
            registry = EncoderMetaRegistry(wait_timeout=1, sweep_timeout=1)
            released = AsyncMock()
            registry.on_release = released

            await registry.note_send_done("req", 2, "10.0.0.1:5000")
            await registry.note_send_done("req", 2, "10.0.0.1:5000")
            released.assert_not_awaited()

            await registry.note_send_done("req", 2, "10.0.0.2:5000")
            released.assert_awaited_once_with("req")

        asyncio.run(run())

    def test_dp_send_counts_the_normalized_destination(self):
        async def run():
            encoder = SimpleNamespace(send=AsyncMock(return_value=True))
            note_send_done = AsyncMock()
            request = {
                "req_id": "req",
                "prefill_host": "127.0.0.1",
                "embedding_port": 5000,
                "session_id": "session",
                "buffer_address": 1234,
                "receive_count": 2,
            }
            with (
                patch.object(encoder_runtime, "async_sock_send", AsyncMock()),
                patch.object(
                    encoder_server.meta_registry,
                    "note_send_done",
                    note_send_done,
                ),
            ):
                await encoder_runtime._dp_worker_handle_request(
                    encoder,
                    None,
                    object(),
                    asyncio.Lock(),
                    0,
                    request,
                    "send",
                )

            note_send_done.assert_awaited_once_with("req", 2, "127.0.0.1:5000")

        asyncio.run(run())


class TestEncoderPreprocessorKimiGrid(CustomTestCase):
    @staticmethod
    def _make_preprocessor(model_type="kimi_vl"):
        preprocessor = EncoderPreprocessor.__new__(EncoderPreprocessor)
        preprocessor.model_type = model_type
        preprocessor.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(
                vision_config=SimpleNamespace(merge_kernel_size=(2, 2))
            )
        )
        preprocessor.image_processor = SimpleNamespace(merge_size=2)
        preprocessor._model_preprocessor = None
        return preprocessor

    @staticmethod
    def _make_encoder():
        return MMEncoder.__new__(MMEncoder)

    def test_grid_metadata_is_safe_to_deserialize(self):
        grid = self._make_preprocessor()._get_mm_grid_dim(
            {"image_grid_hws": np.array([[40, 60]], dtype=np.int64)},
            Modality.IMAGE,
        )
        embedding_data = EmbeddingData(
            req_id="test-request",
            num_parts=1,
            part_idx=0,
            grid_dim=grid,
            modality=Modality.IMAGE,
            embedding=torch.zeros((600, 4)),
        )

        restored = safe_pickle_loads(
            pickle.dumps(embedding_data.copy_without_embedding())
        )

        torch.testing.assert_close(restored.grid_dim, torch.tensor([[40, 60]]))


class TestEncoderDPAbandonedRequest(CustomTestCase):
    @staticmethod
    def _make_dispatcher():
        return DPDispatcher(
            dp_size=1,
            dispatch_sockets=[object()],
            release_sockets=[object()],
            result_socket=object(),
            worker_processes=[],
        )

    def test_dispatch_timeout_notifies_worker_to_release(self):
        async def run():
            dispatcher = self._make_dispatcher()
            sent = []
            release_sent = asyncio.Event()

            async def send(socket, payload):
                message = unwrap_from_pickle(payload)
                sent.append((socket, message))
                if message.get("_dp_type") == _DP_RELEASE_AFTER_ENCODE:
                    release_sent.set()

            request = {"req_id": "timed-out", "modality": "image"}
            with (
                patch(
                    "sglang.srt.disaggregation.encoder.runtime.async_sock_send",
                    side_effect=send,
                ),
                patch(
                    "sglang.srt.disaggregation.encoder.runtime.server_module.ENCODER_REQ_TIMEOUT",
                    0.01,
                ),
            ):
                result = await dispatcher.dispatch(request)
                await asyncio.wait_for(release_sent.wait(), timeout=1)

            self.assertEqual(result["_error_type"], "TimeoutError")
            self.assertIs(sent[0][0], dispatcher.dispatch_sockets[0])
            self.assertEqual(sent[0][1], request)
            self.assertIs(sent[1][0], dispatcher.release_sockets[0])
            self.assertEqual(
                sent[1][1],
                {
                    "_dp_type": _DP_RELEASE_AFTER_ENCODE,
                    "req_id": "timed-out",
                },
            )
            self.assertEqual(dispatcher.pending_counts, [0])
            self.assertNotIn("timed-out", dispatcher.req_id_to_rank)

        asyncio.run(run())

    def test_dispatch_cancellation_notifies_worker_to_release(self):
        async def run():
            dispatcher = self._make_dispatcher()
            encode_sent = asyncio.Event()
            release_sent = asyncio.Event()

            async def send(_socket, payload):
                message = unwrap_from_pickle(payload)
                if message.get("_dp_type") == _DP_RELEASE_AFTER_ENCODE:
                    release_sent.set()
                else:
                    encode_sent.set()

            with patch(
                "sglang.srt.disaggregation.encoder.runtime.async_sock_send",
                side_effect=send,
            ):
                task = asyncio.create_task(
                    dispatcher.dispatch({"req_id": "cancelled", "modality": "image"})
                )
                await encode_sent.wait()
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                await asyncio.wait_for(release_sent.wait(), timeout=1)

            self.assertEqual(dispatcher.pending_counts, [0])
            self.assertNotIn("cancelled", dispatcher.req_id_to_rank)

        asyncio.run(run())

    def test_worker_marks_running_encode_abandoned(self):
        async def run():
            async def encode():
                await asyncio.Event().wait()

            encode_task = asyncio.create_task(encode())
            encoder = SimpleNamespace(
                abandon_request=AsyncMock(),
                release_request=AsyncMock(),
            )
            await _retire_abandoned_encode(encoder, encode_task, "abandoned")

            encoder.abandon_request.assert_awaited_once_with("abandoned")
            encoder.release_request.assert_not_awaited()
            encode_task.cancel()
            await asyncio.gather(encode_task, return_exceptions=True)

        asyncio.run(run())

    def test_worker_preserves_release_before_encode_task_exists(self):
        async def run():
            encoder = MMEncoder.__new__(MMEncoder)
            encoder.rank = 0
            encoder.req_states = {}
            encoder.abandoned_req_ids = set()
            encoder.delivery = SimpleNamespace(release=AsyncMock())

            await _retire_abandoned_encode(encoder, None, "abandoned")
            self.assertIn("abandoned", encoder.abandoned_req_ids)

            state = encoder._acquire_encode_ref("abandoned")
            self.assertTrue(state.release_requested)
            with patch.object(meta_registry, "discard", AsyncMock()):
                await encoder._release_encode_ref(state)

            encoder.delivery.release.assert_awaited_once_with(state)
            self.assertNotIn("abandoned", encoder.req_states)

        asyncio.run(run())

    def test_worker_release_survives_encode_failure(self):
        async def run():
            async def encode():
                raise RuntimeError("bad image")

            encode_task = asyncio.create_task(encode())
            await asyncio.sleep(0)
            encoder = SimpleNamespace(
                abandon_request=AsyncMock(),
                release_request=AsyncMock(),
            )
            await _retire_abandoned_encode(
                encoder,
                encode_task,
                "failed",
            )

            encoder.release_request.assert_awaited_once_with("failed")
            encoder.abandon_request.assert_not_awaited()
            await asyncio.gather(encode_task, return_exceptions=True)

        asyncio.run(run())


class TestMooncakeTransferShutdown(CustomTestCase):
    def test_shutdown_keeps_registration_until_transfer_finishes(self):
        """Cancelling all event-loop tasks must drain an in-flight RDMA write."""

        async def run():
            loop = asyncio.get_running_loop()
            started = asyncio.Event()
            release_transfer = threading.Event()
            transfer_finished = threading.Event()
            deregistration = []

            def transfer_sync(*_args):
                loop.call_soon_threadsafe(started.set)
                if not release_transfer.wait(timeout=5):
                    raise TimeoutError("test did not release the transfer")
                transfer_finished.set()
                return 0

            encoder = MMEncoder.__new__(MMEncoder)
            encoder._element_size = 2
            encoder.engine = SimpleNamespace(
                register=lambda _address, _nbytes: None,
                transfer_sync=transfer_sync,
                deregister=lambda address: deregistration.append(
                    (address, transfer_finished.is_set())
                ),
            )
            embedding = torch.zeros((1, 2), dtype=torch.bfloat16)
            data = SimpleNamespace(req_id="req", shape=embedding.shape, _mr_ptr=None)
            with patch.object(
                encoder_server,
                "get_disagg",
                return_value=SimpleNamespace(encoder_transfer_backend="mooncake"),
            ):
                send = asyncio.create_task(
                    encoder._send(embedding, data, "session", 1234)
                )
                try:
                    await asyncio.wait_for(started.wait(), timeout=5)
                    tasks = asyncio.all_tasks() - {asyncio.current_task()}
                    for task in tasks:
                        task.cancel()
                    # Let cancelled child tasks settle while the worker is blocked.
                    await asyncio.gather(*(tasks - {send}), return_exceptions=True)
                    done, _ = await asyncio.wait({send}, timeout=0.1)
                    self.assertFalse(done)
                    self.assertEqual(deregistration, [])
                finally:
                    release_transfer.set()
                    with self.assertRaises(asyncio.CancelledError):
                        await send

            self.assertEqual(deregistration, [(embedding.data_ptr(), True)])

        asyncio.run(run())


class TestMooncakeRegistration(CustomTestCase):
    def setUp(self):
        self.engine = MooncakeTransferEngine.__new__(MooncakeTransferEngine)
        self.engine.engine = unittest.mock.Mock()
        self.engine.ib_device = "mlx5_0"

    def test_deregister_preserves_backend_failure(self):
        backend_error = OSError("backend failed")
        self.engine.engine.unregister_memory.side_effect = backend_error

        with self.assertRaisesRegex(RuntimeError, "deregistration failed") as ctx:
            self.engine.deregister(1234)

        self.assertIs(ctx.exception.__cause__, backend_error)


class TestEncoderAsyncPipeline(CustomTestCase):
    @staticmethod
    def _req(req_id: str) -> dict:
        return {
            "req_id": req_id,
            "modality": "image",
            "mm_items": ["img"],
            "num_parts": 1,
            "part_idx": 0,
        }

    @staticmethod
    def _prep_res(reqs):
        n = len(reqs)
        feats = torch.cat(
            [torch.full((8, 2), -1.0 if r["req_id"] == "bad" else 1.0) for r in reqs]
        )
        grids = torch.tensor([[1, 2, 4]] * n)
        return EncoderPreprocessResult(
            {"pixel_values": feats, "image_grid_thw": grids}, grids, [2] * n
        ), [1] * n

    @classmethod
    @contextlib.asynccontextmanager
    async def _env(
        cls,
        process_fn,
        forward_fn,
        *,
        sockets=(),
        max_bs=1,
        coalesce=False,
        gpu_preproc=False,
        vision_config=None,
        device="cpu",
        gpu_id=0,
        on_release=None,
        sent_mm=None,
    ):
        enc = MMEncoder.__new__(MMEncoder)
        enc.rank, enc.device, enc.gpu_id, enc.model_type = 0, device, gpu_id, "qwen3_vl"
        enc.transfer_backend = "mooncake"
        enc.cache_namespace = "sha256:" + "12" * 32
        enc.use_mooncake = enc.mm_global_cache_enabled = False
        enc._embedding_dims, enc._embedding_dtype, enc._element_size = (
            {Modality.IMAGE: 2, Modality.VIDEO: 2},
            torch.float32,
            4,
        )
        enc.req_states, enc.abandoned_req_ids, enc.encode_dispatch_lock = (
            {},
            set(),
            asyncio.Lock(),
        )
        enc.profiler = SimpleNamespace(step=lambda: None, profiler=None)

        async def _send(state, _dest):
            mm_data = await enc._wait_for_embedding(state)
            if sent_mm is not None:
                sent_mm.append(mm_data)

        enc.delivery = SimpleNamespace(
            send=_send, release=AsyncMock(side_effect=on_release)
        )
        enc.model = SimpleNamespace(
            get_image_feature=forward_fn, get_video_feature=forward_fn
        )
        preproc = EncoderPreprocessor.__new__(EncoderPreprocessor)
        preproc.model_type = enc.model_type
        preproc.use_image_processor_gpu = gpu_preproc
        preproc.vision_config = vision_config or {}
        preproc.process_batch_mm_items = process_fn
        preproc._supported_modalities = frozenset({Modality.IMAGE, Modality.VIDEO})
        enc.preprocessor = preproc
        sched = EncoderScheduler(
            enc,
            send_sockets=list(sockets),
            max_batch_size=max_bs,
            coalesce_same_turn=coalesce,
        )
        with (
            patch.object(
                encoder_server,
                "get_parallel",
                return_value=SimpleNamespace(tp_group=SimpleNamespace(world_size=1)),
            ),
            patch.object(
                encoder_server,
                "get_mm",
                return_value=SimpleNamespace(enable_prefix_mm_cache=False),
            ),
            patch.object(
                encoder_server,
                "meta_registry",
                EncoderMetaRegistry(wait_timeout=5, sweep_timeout=60),
            ),
        ):
            sched.start()
            try:
                yield enc, sched
            finally:
                await sched.stop()
                enc.close()

    @staticmethod
    async def _wait_prepared(sched: EncoderScheduler) -> None:
        async def _poll():
            while sched._prepared_queue.qsize() < 1:
                await asyncio.sleep(0)

        await asyncio.wait_for(_poll(), timeout=2)

    def test_async_pipeline_overlaps_cpu_prepare_with_gpu_forward(self):
        async def run():
            loop, main_tid = asyncio.get_running_loop(), threading.get_ident()
            gpu1_started, prep2_done = asyncio.Event(), asyncio.Event()
            release_gpu1 = threading.Event()
            gpu_tids, prepped = [], []

            async def process_fn(reqs, _mod):
                prepped.extend(r["req_id"] for r in reqs)
                if reqs[0]["req_id"] == "r2":
                    prep2_done.set()
                return self._prep_res(reqs)

            def forward_fn(_items):
                gpu_tids.append(threading.get_ident())
                if len(gpu_tids) == 1:
                    loop.call_soon_threadsafe(gpu1_started.set)
                    self.assertTrue(release_gpu1.wait(timeout=5))
                return torch.ones((2, 2), dtype=torch.float32)

            try:
                async with self._env(process_fn, forward_fn) as (enc, sched):
                    t1 = asyncio.create_task(sched.submit(self._req("r1")))
                    await asyncio.wait_for(gpu1_started.wait(), timeout=2)
                    probe_done = asyncio.Event()
                    loop.call_soon(probe_done.set)
                    await asyncio.wait_for(probe_done.wait(), timeout=1)
                    t2 = asyncio.create_task(sched.submit(self._req("r2")))
                    await asyncio.wait_for(prep2_done.wait(), timeout=2)
                    await self._wait_prepared(sched)
                    # _prepare_slot=1 keeps at most 2 active batches (r3 stays queued).
                    t3 = asyncio.create_task(sched.submit(self._req("r3")))
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
                    self.assertEqual(prepped, ["r1", "r2"])
                    self.assertFalse(t1.done())
                    release_gpu1.set()
                    self.assertEqual(
                        await asyncio.wait_for(asyncio.gather(t1, t2, t3), timeout=2),
                        [(16, 2, 2, None, None)] * 3,
                    )
                    self.assertTrue(all(tid != main_tid for tid in gpu_tids))
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    enc._get_gpu_executor()
            finally:
                release_gpu1.set()

        asyncio.run(run())

    def test_async_pipeline_gating_falls_back_to_serial(self):
        async def run():
            cases = (
                ("tp>1", [object()], False, None),
                ("gpu_preproc", [], True, None),
                ("vision_cfg_cuda", [], False, {"image": {"device": "cuda"}}),
            )
            for label, sockets, gpu_preproc, vcfg in cases:
                with self.subTest(label=label):
                    async with self._env(
                        AsyncMock(),
                        Mock(),
                        sockets=sockets,
                        gpu_preproc=gpu_preproc,
                        vision_config=vcfg,
                    ) as (enc, sched):
                        self.assertFalse(sched._use_async_pipeline())
                        self.assertIsNone(sched._execute_task)
                        self.assertIsNone(sched._prepared_queue)
                        if sockets:
                            enc.tp_size = 2
                            tid = await enc._run_on_gpu_thread(threading.get_ident)
                            self.assertEqual(tid, threading.get_ident())

        asyncio.run(run())

    def test_prepared_batch_cleanup_on_timeout_and_stop(self):
        async def run():
            loop = asyncio.get_running_loop()
            gpu_started, r2_released = asyncio.Event(), asyncio.Event()
            release_gpu = threading.Event()
            forward_calls = 0

            def forward_fn(_items):
                nonlocal forward_calls
                forward_calls += 1
                loop.call_soon_threadsafe(gpu_started.set)
                self.assertTrue(release_gpu.wait(timeout=5))
                return torch.ones((2, 2), dtype=torch.float32)

            async def on_release(state):
                if state.req_id == "r2":
                    r2_released.set()

            try:
                async with self._env(
                    lambda r, _: asyncio.sleep(0, self._prep_res(r)),
                    forward_fn,
                    on_release=on_release,
                ) as (enc, sched):
                    t1 = asyncio.create_task(sched.submit(self._req("r1")))
                    await asyncio.wait_for(gpu_started.wait(), timeout=2)
                    t2 = asyncio.create_task(sched.submit(self._req("r2")))
                    await self._wait_prepared(sched)
                    state2 = enc.req_states["r2"]
                    early_send = asyncio.create_task(
                        enc.send_to_destination(state2, None)
                    )
                    await asyncio.sleep(0)
                    self.assertEqual(state2.active_sends, 1)
                    t2.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await t2
                    await enc.release_request("r2")
                    # Timed-out r1 keeps Mooncake error metadata after Stage 2 exits.
                    t1.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await t1
                    await encoder_server.meta_registry.publish(
                        "r1", 0, 0, 0, error="encoder batch timed out"
                    )
                    await enc.release_request("r1", preserve_metadata=True)
                    release_gpu.set()
                    with self.assertRaises(InternalError):
                        await asyncio.wait_for(early_send, timeout=2)
                    await asyncio.wait_for(r2_released.wait(), timeout=2)
                    self.assertEqual((forward_calls, state2.active_encodes), (1, 0))
                    self.assertNotIn("r2", enc.req_states)
                    self.assertEqual(
                        encoder_server.meta_registry._rid_to_meta.get("r1"),
                        {"error": "encoder batch timed out"},
                    )

                    gpu_started.clear()
                    release_gpu.clear()
                    t3 = asyncio.create_task(sched.submit(self._req("r3")))
                    await asyncio.wait_for(gpu_started.wait(), timeout=2)
                    t4 = asyncio.create_task(sched.submit(self._req("r4")))
                    await self._wait_prepared(sched)
                    state4 = enc.req_states["r4"]
                    await sched.stop()
                    for task in (t3, t4):
                        with self.assertRaisesRegex(RuntimeError, "stopped"):
                            await asyncio.wait_for(task, timeout=2)
                    self.assertEqual((state4.active_encodes, enc.req_states), (0, {}))
            finally:
                release_gpu.set()

        asyncio.run(run())

    def test_batch_bad_request_retries_individually_and_binds_gpu_device(self):
        async def run():
            main_tid = threading.get_ident()
            for stage in ("prepare", "execute"):
                with self.subTest(stage=stage):
                    loop = asyncio.get_running_loop()
                    bound, sent_mm, max_batch = [], [], 0
                    exec_entered = asyncio.Event()
                    release_exec = threading.Event()

                    async def process_fn(reqs, _mod, st=stage):
                        nonlocal max_batch
                        max_batch = max(max_batch, len(reqs))
                        if st == "prepare" and any(r["req_id"] == "bad" for r in reqs):
                            raise ValueError("corrupt")
                        return self._prep_res(reqs)

                    def forward_fn(items, st=stage):
                        feat = items[0].feature
                        if st == "execute" and bool((feat < 0).any()):
                            if feat.shape[0] > 8:
                                loop.call_soon_threadsafe(exec_entered.set)
                                self.assertTrue(release_exec.wait(timeout=5))
                            raise BadRequestError("bad feature")
                        return torch.ones((2 * (feat.shape[0] // 8), 2))

                    with patch.object(
                        encoder_server.current_platform,
                        "set_device",
                        side_effect=lambda d: bound.append((threading.get_ident(), d)),
                    ):
                        async with self._env(
                            process_fn,
                            forward_fn,
                            max_bs=2,
                            coalesce=True,
                            device="cuda",
                            gpu_id=3,
                            sent_mm=sent_mm,
                        ) as (enc, sched):
                            meta_wait = asyncio.create_task(
                                encoder_server.meta_registry.wait("good")
                            )
                            await asyncio.sleep(0)
                            encoder_server.rid_to_receive_endpoint["good"] = {
                                "tcp://127.0.0.1:1"
                            }
                            try:
                                t_good = asyncio.create_task(
                                    sched.submit(self._req("good"))
                                )
                                t_bad = asyncio.create_task(
                                    sched.submit(self._req("bad"))
                                )
                                early_send = None
                                if stage == "execute":
                                    await asyncio.wait_for(
                                        exec_entered.wait(), timeout=2
                                    )
                                    early_send = asyncio.create_task(
                                        enc.send_to_destination(
                                            enc.req_states["good"], None
                                        )
                                    )
                                    await asyncio.sleep(0)
                                    release_exec.set()
                                res_good, res_bad = await asyncio.wait_for(
                                    asyncio.gather(t_good, t_bad), timeout=2
                                )
                                meta = await asyncio.wait_for(meta_wait, timeout=2)
                                self.assertEqual(meta["embedding_size"], 16)
                                self.assertIn(
                                    "good", encoder_server.rid_to_receive_endpoint
                                )
                                if early_send is not None:
                                    await asyncio.wait_for(early_send, timeout=2)
                                    self.assertTrue(
                                        sent_mm and sent_mm[0].embedding is not None
                                    )
                                self.assertEqual(
                                    (max_batch, res_good, res_bad[4]),
                                    (2, (16, 2, 2, None, None), 400),
                                )
                                self.assertTrue(
                                    bound
                                    and all(
                                        tid != main_tid and d == torch.device("cuda", 3)
                                        for tid, d in bound
                                    )
                                )
                            finally:
                                release_exec.set()
                                encoder_server.rid_to_receive_endpoint.pop("good", None)

        asyncio.run(run())

    def test_dp_video_holds_lock_and_same_req_id_retry_waits_for_retire(self):
        async def run():
            loop = asyncio.get_running_loop()
            gpu_started = asyncio.Event()
            release_gpu = threading.Event()
            prep_calls = 0

            async def process_fn(reqs, mod):
                nonlocal prep_calls
                prep_calls += 1
                res = self._prep_res(reqs)
                if mod == Modality.VIDEO:
                    res[0].mm_inputs["pixel_values_videos"] = res[0].mm_inputs.pop(
                        "pixel_values"
                    )
                    res[0].mm_inputs["video_grid_thw"] = res[0].mm_inputs.pop(
                        "image_grid_thw"
                    )
                return res

            def forward_fn(_items):
                loop.call_soon_threadsafe(gpu_started.set)
                self.assertTrue(release_gpu.wait(timeout=5))
                return torch.ones((2, 2), dtype=torch.float32)

            try:
                async with self._env(process_fn, forward_fn) as (enc, sched):
                    vreq = {**self._req("vid1"), "modality": "video"}
                    vtask = asyncio.create_task(
                        encoder_runtime.execute_encode_pipeline(enc, sched, vreq)
                    )
                    await asyncio.wait_for(gpu_started.wait(), timeout=2)
                    health = asyncio.create_task(
                        encoder_runtime._dp_worker_health_encode(enc)
                    )
                    await asyncio.sleep(0)
                    self.assertFalse(health.done())
                    release_gpu.set()
                    await asyncio.wait_for(vtask, timeout=2)
                    await asyncio.wait_for(health, timeout=2)
                    await enc.release_request("vid1")

                    # Waiting duplicate req_id B timing out must not overwrite A's
                    # metadata or release active A; idle state reuse updates owner_token.
                    gpu_started.clear()
                    release_gpu.clear()
                    prep_before = prep_calls
                    task_a = asyncio.create_task(
                        encoder_runtime.execute_encode_pipeline(
                            enc, sched, self._req("dup")
                        )
                    )
                    await asyncio.wait_for(gpu_started.wait(), timeout=2)
                    state_a = enc.req_states["dup"]
                    orig_timeout = sched.request_timeout
                    sched.request_timeout = 0.01
                    try:
                        with self.assertRaises(asyncio.TimeoutError):
                            await encoder_runtime.execute_encode_pipeline(
                                enc, sched, self._req("dup")
                            )
                    finally:
                        sched.request_timeout = orig_timeout
                    self.assertEqual(prep_calls, prep_before + 1)
                    self.assertFalse(state_a.release_requested)
                    self.assertEqual(
                        encoder_server.meta_registry._rid_to_meta["dup"][
                            "embedding_size"
                        ],
                        16,
                    )
                    release_gpu.set()
                    content_a = await asyncio.wait_for(task_a, timeout=2)
                    self.assertEqual(content_a["embedding_size"], 16)
                    new_token = object()
                    enc._acquire_encode_ref("dup", owner_token=new_token)
                    self.assertIs(state_a.owner_token, new_token)
                    await enc._release_encode_ref(state_a)
                    await enc.release_request("dup", owner_token=new_token)
                    self.assertTrue(state_a.released)

                    # Cancelling _release_encode_states mid-wait releases send-free peers
                    # immediately and zeroes every active_encodes.
                    sa = enc._acquire_encode_ref("a")
                    sb = enc._acquire_encode_ref("b")
                    sa.release_requested = sb.release_requested = True
                    sa.active_sends = 1
                    rel_task = asyncio.create_task(enc._release_encode_states([sa, sb]))

                    async def _wait_b_released():
                        while "b" in enc.req_states:
                            await asyncio.sleep(0)

                    await asyncio.wait_for(_wait_b_released(), timeout=2)
                    rel_task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await rel_task
                    self.assertEqual((sa.active_encodes, sb.active_encodes), (0, 0))
                    self.assertTrue(sb.released)
                    self.assertNotIn("b", enc.req_states)
                    sa.active_sends = 0
                    await enc.release_request("a")
            finally:
                release_gpu.set()

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()

import ctypes
import os
import unittest
from unittest.mock import patch

import torch

from sglang.srt.distributed.device_communicators import custom_all_reduce_utils as caru
from sglang.srt.utils import cuda_vmm_utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

GPU_2 = "GPU-22222222-2222-2222-2222-222222222222"
GPU_7 = "GPU-77777777-7777-7777-7777-777777777777"


class TestP2pCacheFilename(CustomTestCase):
    def test_uuid_and_integer_masks(self):
        filename_for = caru._gpu_p2p_cache_filename
        self.assertEqual(filename_for("7,2"), "gpu_p2p_access_cache_for_7,2.json")

        long_int = filename_for(",".join(str(i) for i in range(128)))
        self.assertTrue(long_int.startswith("gpu_p2p_access_cache_for_sha256-"))
        self.assertLessEqual(len(os.fsencode(long_int)), 255)

        uuids = [f"GPU-00000000-0000-0000-0000-{i:012x}" for i in range(8)]
        mask = ",".join(uuids)
        hashed = filename_for(mask)
        self.assertTrue(hashed.startswith("gpu_p2p_access_cache_for_sha256-"))
        self.assertLessEqual(len(os.fsencode(hashed)), 255)
        self.assertEqual(hashed, filename_for(mask))
        self.assertNotEqual(hashed, filename_for(",".join(reversed(uuids))))
        self.assertNotEqual(hashed, filename_for(",".join(uuids[:-1])))

    def test_hashed_cache_filename_is_deterministic_and_host_independent(self):
        filename_for = caru._gpu_p2p_cache_filename
        mask = f"{GPU_7},{GPU_2}"
        with patch.object(caru.socket, "gethostname", return_value="node-a"):
            name_a = filename_for(mask)
        with patch.object(caru.socket, "gethostname", return_value="node-b"):
            name_b = filename_for(mask)
        self.assertEqual(name_a, name_b)
        self.assertNotEqual(name_a, filename_for(f"{GPU_2},{GPU_7}"))
        self.assertNotEqual(name_a, filename_for(GPU_7))


class TestCudaVisibleDevices(CustomTestCase):
    def setUp(self):
        uuids = [f"GPU-00000000-0000-0000-0000-{i:012x}" for i in range(8)]
        uuids[2], uuids[7] = GPU_2, GPU_7
        self.nvml_uuids = self.enterContext(
            patch.object(torch.cuda, "_raw_device_uuid_nvml", return_value=uuids)
        )
        self.nvml = self.enterContext(patch.object(cuda_vmm_utils, "pynvml"))
        self.enterContext(patch.dict(os.environ))

    def test_unset_empty_and_integer_masks(self):
        get_id = cuda_vmm_utils.get_physical_device_id
        for value in (None, ""):
            with self.subTest(value=value):
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                if value is not None:
                    os.environ["CUDA_VISIBLE_DEVICES"] = value
                with patch.object(torch.cuda, "device_count", return_value=8):
                    self.assertEqual(get_id(torch.device("cuda:3")), 3)

        os.environ["CUDA_VISIBLE_DEVICES"] = "7,2"
        self.assertEqual(get_id(torch.device("cuda:1")), 2)
        self.nvml_uuids.assert_not_called()

    def test_uuid_full_and_prefix_masks(self):
        get_id = cuda_vmm_utils.get_physical_device_id
        os.environ["CUDA_VISIBLE_DEVICES"] = f"{GPU_7},{GPU_2}"
        self.assertEqual(get_id(torch.device("cuda:0")), 7)
        self.assertEqual(get_id(torch.device("cuda:1")), 2)

        os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-7777"
        self.assertEqual(get_id(torch.device("cuda:0")), 7)

        os.environ["CUDA_VISIBLE_DEVICES"] = f"{GPU_2},GPU-7777"
        self.nvml_uuids.return_value[0] = "GPU-77778888-7777-7777-7777-777777777777"
        with self.assertRaises(RuntimeError):
            get_id(torch.device("cuda:1"))

    def test_rejected_masks_hip_and_missing_helper(self):
        get_id = cuda_vmm_utils.get_physical_device_id
        for mask in (f"{GPU_7},2", GPU_7.removeprefix("GPU-"), GPU_7.lower(), "bad"):
            with self.subTest(mask=mask):
                os.environ["CUDA_VISIBLE_DEVICES"] = mask
                with self.assertRaisesRegex(ValueError, "only integer ordinals"):
                    get_id(torch.device("cuda:0"))

        os.environ["CUDA_VISIBLE_DEVICES"] = f"MIG-{GPU_7}/0/0"
        with self.assertRaisesRegex(ValueError, "MIG devices cannot be mapped"):
            get_id(torch.device("cuda:0"))

        os.environ["CUDA_VISIBLE_DEVICES"] = GPU_7
        with patch.object(torch.version, "hip", "7.0.0"):
            with self.assertRaisesRegex(ValueError, "requires CUDA"):
                get_id(torch.device("cuda:0"))

        with patch.object(torch.cuda, "_get_nvml_device_index", None):
            with self.assertRaisesRegex(RuntimeError, "NVML device-index helper"):
                get_id(torch.device("cuda:0"))
        self.nvml_uuids.assert_not_called()

    def test_fabric_clique_manages_nvml_and_init_failure_still_gathers(self):
        class FabricInfo(ctypes.Structure):
            _fields_ = [
                ("clusterUuid", ctypes.c_ubyte * 16),
                ("state", ctypes.c_uint),
                ("partitionId", ctypes.c_uint),
            ]

        os.environ["CUDA_VISIBLE_DEVICES"] = f"{GPU_7},{GPU_2}"
        self.nvml.c_nvmlGpuFabricInfo_t.return_value = FabricInfo(
            (ctypes.c_ubyte * 16)(*range(16)), 3, 12
        )
        with patch.object(cuda_vmm_utils, "_NVML_GPU_FABRIC_INFO_V3_TYPE", None):
            self.assertEqual(
                cuda_vmm_utils._gpu_fabric_clique(torch.device("cuda:0")),
                (bytes(range(16)), 12),
            )
        self.nvml.nvmlInit.assert_called_once()
        self.nvml.nvmlDeviceGetHandleByIndex.assert_called_once_with(7)
        self.nvml.nvmlShutdown.assert_called_once()

        self.nvml.reset_mock()
        self.nvml.nvmlInit.side_effect = RuntimeError("NVML init failed")
        group = object()
        with patch.object(caru, "dist") as dist:
            dist.get_world_size.return_value = 2
            self.assertFalse(caru.is_one_nvlink_clique(group, torch.device("cuda:0")))
            dist.all_gather_object.assert_called_once_with(
                [None, None], None, group=group
            )
        self.nvml.nvmlShutdown.assert_not_called()

    def test_gather_physical_device_ids_success_and_single_rank_failure(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = f"{GPU_7},{GPU_2}"
        group = object()
        with patch.object(caru, "dist") as dist:
            dist.get_world_size.return_value = 2

            def ok_gather(outputs, value, *, group):
                self.assertEqual(int(value), 7)
                outputs[0].fill_(7)
                outputs[1].fill_(2)

            dist.all_gather.side_effect = ok_gather
            self.assertEqual(
                caru.gather_physical_device_ids(group, torch.device("cuda:0")), [7, 2]
            )
            dist.all_gather.assert_called_once()

        self.nvml_uuids.side_effect = [
            self.nvml_uuids.return_value,
            OSError("NVML UUID lookup failed"),
        ]
        with (
            patch.object(caru, "dist") as dist,
            self.assertLogs(caru.logger, level="WARNING") as logs,
        ):
            dist.get_world_size.return_value = 2
            for rank, local_index in enumerate((7, -1)):
                with self.subTest(rank=rank):
                    dist.get_rank.return_value = rank

                    def fail_gather(outputs, value, *, group):
                        self.assertEqual(int(value), local_index)
                        outputs[0].fill_(7)
                        outputs[1].fill_(-1)

                    dist.all_gather.side_effect = fail_gather
                    self.assertIsNone(
                        caru.gather_physical_device_ids(
                            group, torch.device("cuda", rank)
                        )
                    )
            self.assertEqual(dist.all_gather.call_count, 2)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("cuda:1: NVML UUID lookup failed", logs.output[0])

    def test_callers_degrade_cleanly_when_gather_returns_none(self):
        group, device = object(), torch.device("cuda:0")
        with (
            patch.object(caru, "dist") as dist,
            patch.object(caru, "in_the_same_node_as", return_value=[True, True]),
            patch.object(caru, "gather_physical_device_ids", return_value=None),
            patch.object(caru, "is_full_nvlink") as is_full_nvlink,
            patch.object(caru, "can_p2p") as can_p2p,
        ):
            dist.get_backend.return_value = "gloo"
            dist.get_world_size.return_value = 2
            dist.get_rank.return_value = 0
            self.assertFalse(caru.in_one_nvlink_domain(group, device))
            self.assertIsNone(
                caru.can_use_custom_all_reduce_with_nvlink(
                    group, device, [2], "CustomAllreduce"
                )
            )
            is_full_nvlink.assert_not_called()
            can_p2p.assert_not_called()


if __name__ == "__main__":
    unittest.main()

"""Unit tests for KV cache quantization strategies - no server, no model loading."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=22, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.test_utils import CustomTestCase


class TestCPUFP8KVCacheMethod(CustomTestCase):
    def test_static_scale_quantize_and_store(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            CPUFP8KVCacheMethod,
        )

        method = CPUFP8KVCacheMethod()
        buffers = method.create_buffers(4, 2, 8, 1, "cpu")
        loc = torch.tensor([1, 3])
        cache_k = torch.randn(2, 2, 8, dtype=torch.bfloat16)
        cache_v = torch.randn(2, 2, 8, dtype=torch.bfloat16)

        method.quantize_and_store(
            buffers["k_buffer"][0],
            buffers["v_buffer"][0],
            buffers["k_scale_buffer"],
            buffers["v_scale_buffer"],
            loc,
            cache_k,
            cache_v,
            k_scale=0.5,
            v_scale=0.25,
            native_k_scale_buffer=None,
            native_v_scale_buffer=None,
        )

        torch.testing.assert_close(
            buffers["k_buffer"][0][loc].float(),
            (cache_k / 0.5).to(torch.float8_e4m3fn).float(),
        )
        torch.testing.assert_close(
            buffers["v_buffer"][0][loc].float(),
            (cache_v / 0.25).to(torch.float8_e4m3fn).float(),
        )
        self.assertIsNone(buffers["k_scale_buffer"])
        self.assertIsNone(buffers["v_scale_buffer"])
        self.assertEqual(method.compute_cell_size(2, 8, 1, 4), 128)

    def test_defaults_to_unit_scales(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            CPUFP8KVCacheMethod,
        )

        method = CPUFP8KVCacheMethod()
        buffers = method.create_buffers(1, 1, 8, 1, "cpu")
        cache = torch.ones(1, 1, 8, dtype=torch.bfloat16)
        method.quantize_and_store(
            buffers["k_buffer"][0],
            buffers["v_buffer"][0],
            buffers["k_scale_buffer"],
            buffers["v_scale_buffer"],
            torch.tensor([0]),
            cache,
            cache,
        )

        expected = cache.to(torch.float8_e4m3fn)
        torch.testing.assert_close(buffers["k_buffer"][0][0], expected[0])
        torch.testing.assert_close(buffers["v_buffer"][0][0], expected[0])


class TestNVFP4KVCacheMethod(CustomTestCase):
    """Test NVFP4KVCacheMethod buffer creation and properties."""

    def test_native_v_scale_swizzle_reference(self):
        from sglang.test.kernels.nvfp4_kv_reference import (
            nvfp4_v_scale_swizzle_indices,
        )

        token = torch.arange(16)[:, None]
        scale = torch.arange(8)[None, :]
        swizzled_token, swizzled_scale = nvfp4_v_scale_swizzle_indices(
            token, scale, scale_dim=8
        )

        # Every logical (token, scale) pair maps bijectively inside each
        # four-token group and agrees with FlashInfer/TRT-LLM's published map.
        flat = (swizzled_token * 8 + swizzled_scale).flatten()
        self.assertEqual(torch.unique(flat).numel(), 16 * 8)
        self.assertEqual(
            (swizzled_token[3, 7].item(), swizzled_scale[3, 7].item()), (3, 7)
        )
        self.assertEqual(
            (swizzled_token[1, 4].item(), swizzled_scale[1, 4].item()), (2, 1)
        )

    def test_sm100_scale_loading_preserves_uncalibrated_fallback(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            NVFP4KVCacheMethod,
        )

        attention = SimpleNamespace(
            layer_id=0,
            k_scale=torch.tensor(1.0),
            v_scale=torch.tensor(1.0),
        )
        model = SimpleNamespace(
            layers=[SimpleNamespace(self_attn=SimpleNamespace(attn=attention))]
        )
        method = NVFP4KVCacheMethod(num_layers=1, device="cpu")

        with patch(
            "sglang.srt.layers.quantization.fp4_kv_cache_quant_method.get_platform",
            return_value=SimpleNamespace(is_sm100=True),
        ):
            method.load_scales_from_model(model)

        self.assertEqual(method.get_bmm_scales(0), (1.0, 1.0))

    def test_sm100_scale_loading_converts_calibrated_checkpoint_scales(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            NVFP4KVCacheMethod,
        )

        attention = SimpleNamespace(
            layer_id=0,
            k_scale=torch.tensor(0.002),
            v_scale=torch.tensor(0.003),
        )
        model = SimpleNamespace(
            layers=[SimpleNamespace(self_attn=SimpleNamespace(attn=attention))]
        )
        method = NVFP4KVCacheMethod(num_layers=1, device="cpu")

        with patch(
            "sglang.srt.layers.quantization.fp4_kv_cache_quant_method.get_platform",
            return_value=SimpleNamespace(is_sm100=True),
        ):
            method.load_scales_from_model(model)

        k_scale, v_scale = method.get_bmm_scales(0)
        self.assertAlmostEqual(k_scale, 0.012)
        self.assertAlmostEqual(v_scale, 0.018)


class TestFP4MXBlock16KVQuantizeUtil(CustomTestCase):
    """Test the existing block-16 FP4 FP4MXBlock16KVQuantizeUtil roundtrip."""

    def test_roundtrip_cpu(self):
        from sglang.srt.layers.quantization.kvfp4_tensor import (
            FP4MXBlock16KVQuantizeUtil,
        )

        x = torch.randn(4, 8, 128, dtype=torch.bfloat16)
        packed, scales = FP4MXBlock16KVQuantizeUtil.batched_quantize(x)
        reconstructed = FP4MXBlock16KVQuantizeUtil.batched_dequantize(packed, scales)

        self.assertEqual(reconstructed.shape, x.shape)
        rel_error = (
            x.float() - reconstructed.float()
        ).abs().mean() / x.float().abs().mean()
        self.assertLess(rel_error, 0.5)


def _rel_rms(approx: torch.Tensor, exact: torch.Tensor) -> float:
    diff = approx.float() - exact.float()
    return (diff.pow(2).mean() / exact.float().pow(2).mean()).sqrt().item()


def _k8v4_pool(*, size: int, head_num: int, head_dim: int, layer_num: int):
    from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
        get_kv_cache_quant_method,
    )
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    return MHATokenToKVPool(
        size=size,
        page_size=1,
        dtype=torch.float4_e2m1fn_x2,
        head_num=head_num,
        head_dim=head_dim,
        layer_num=layer_num,
        device="cpu",
        enable_memory_saver=False,
        enable_alt_stream=False,
        quant_method=get_kv_cache_quant_method("k8v4_mx_block16"),
    )


class TestK8V4MXBlock16KVCacheMethod(CustomTestCase):
    """FP8 E4M3 keys with the fp4_mx_block16 value path in one MHA pool."""

    def test_buffers_and_cell_size_match_real_bytes(self):
        pool = _k8v4_pool(size=31, head_num=2, head_dim=128, layer_num=3)
        rows = 32  # size + page_size

        self.assertEqual(tuple(pool.k_buffer[0].shape), (rows, 2, 128))
        self.assertEqual(tuple(pool.v_buffer[0].shape), (rows, 2, 64))
        self.assertEqual(tuple(pool.v_scale_buffer[0].shape), (rows, 2 * 128 // 16))
        self.assertIsNone(pool.k_scale_buffer)
        self.assertIsNone(pool.dq_k_buffer)
        self.assertTrue(
            all(b.dtype == torch.uint8 for b in pool.k_buffer + pool.v_buffer)
        )

        k_bytes, v_bytes = pool.get_kv_size_bytes()
        cell = pool.quant_method.compute_cell_size(2, 128, 3, 1)
        self.assertEqual(cell * rows, k_bytes + v_bytes)
        # K 128 + V 64 + V scales 8 bytes per token and head at d = 128.
        self.assertEqual(pool.quant_method.compute_cell_size(1, 128, 1, 1), 200)
        # Slot moves must reach the V scales even though K has none.
        self.assertEqual(len(pool.data_ptrs), 3 * 3)

    def test_key_round_trip_is_fp8_sized_and_saturates(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            K8V4MXBlock16KVCacheMethod,
        )

        method = K8V4MXBlock16KVCacheMethod()
        x = torch.randn(4096, 8, 128, generator=torch.Generator().manual_seed(0))
        x = x.to(torch.bfloat16)
        k_hat = method.dequantize_key(method.quantize_key(x), None, layer_id=0)

        self.assertEqual(k_hat.dtype, torch.bfloat16)
        # E4M3 keeps 3 mantissa bits: relative RMS near 0.026 on normal data.
        self.assertAlmostEqual(_rel_rms(k_hat, x), 0.026, delta=0.002)

        big = torch.tensor([[[1000.0, -1000.0, 448.0, -500.0]]], dtype=torch.bfloat16)
        big_hat = method.dequantize_key(method.quantize_key(big), None, layer_id=0)
        self.assertEqual(big_hat.float().tolist(), [[[448.0, -448.0, 448.0, -448.0]]])

    def test_values_match_fp4_mx_block16_bit_for_bit(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            get_kv_cache_quant_method,
        )

        k8v4 = get_kv_cache_quant_method("k8v4_mx_block16")
        mx = get_kv_cache_quant_method("fp4_mx_block16")
        k8v4_buf = k8v4.create_buffers(8, 2, 128, 1, "cpu")
        mx_buf = mx.create_buffers(8, 2, 128, 1, "cpu")
        gen = torch.Generator().manual_seed(1)
        cache_k = torch.randn(5, 2, 128, generator=gen).to(torch.bfloat16)
        cache_v = torch.randn(5, 2, 128, generator=gen).to(torch.bfloat16)
        loc = torch.tensor([0, 2, 3, 5, 7])

        for method, buf in ((k8v4, k8v4_buf), (mx, mx_buf)):
            method.quantize_and_store(
                buf["k_buffer"][0],
                buf["v_buffer"][0],
                buf["k_scale_buffer"] and buf["k_scale_buffer"][0],
                buf["v_scale_buffer"][0],
                loc,
                cache_k,
                cache_v,
            )

        self.assertTrue(torch.equal(k8v4_buf["v_buffer"][0], mx_buf["v_buffer"][0]))
        self.assertTrue(
            torch.equal(k8v4_buf["v_scale_buffer"][0], mx_buf["v_scale_buffer"][0])
        )
        v_k8v4 = k8v4.dequantize_value(
            k8v4_buf["v_buffer"][0], k8v4_buf["v_scale_buffer"][0], layer_id=0
        )
        v_mx = mx.dequantize_value(
            mx_buf["v_buffer"][0], mx_buf["v_scale_buffer"][0], layer_id=0
        )
        self.assertTrue(torch.equal(v_k8v4, v_mx))

    def test_pool_reads_each_side_by_its_own_rule_and_moves_v_scales(self):
        pool = _k8v4_pool(size=16, head_num=2, head_dim=128, layer_num=1)
        gen = torch.Generator().manual_seed(2)
        cache_k = torch.randn(4, 2, 128, generator=gen).to(torch.bfloat16)
        cache_v = torch.randn(4, 2, 128, generator=gen).to(torch.bfloat16)
        loc = torch.tensor([1, 2, 3, 4])
        pool.set_kv_buffer(SimpleNamespace(layer_id=0), loc, cache_k, cache_v)

        keys, values = pool.get_key_buffer(0), pool.get_value_buffer(0)
        self.assertEqual((keys.dtype, values.dtype), (torch.bfloat16, torch.bfloat16))
        self.assertLess(_rel_rms(keys[loc], cache_k), 0.04)
        self.assertLess(_rel_rms(values[loc], cache_v), 0.2)

        pool.use_native_move_kv_cache = True
        pool.move_kv_cache(torch.tensor([9, 10]), torch.tensor([1, 2]))
        self.assertTrue(torch.equal(pool.get_key_buffer(0)[9:11], keys[1:3]))
        self.assertTrue(torch.equal(pool.get_value_buffer(0)[9:11], values[1:3]))


if __name__ == "__main__":
    unittest.main()

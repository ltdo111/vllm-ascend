# SPDX-License-Identifier: Apache-2.0
'''Focused tests for direct Mooncake V2 DSA conversion.'''

import inspect
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.converter.deepseek_v4 import (
    CONVERTER_KEY,
    STAGING_BYTES_PER_ROW,
    DeepSeekV4Converter,
    map_blocks,
)
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.converter.registry import get_converter
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.staging_config import (
    HeterogeneousStagingConfig,
)


def _metadata(*, block_ids: list[int], full_ids: list[int], remote: bool = False):
    return SimpleNamespace(
        num_blocks=16,
        group_indices=[0],
        layer_block_sizes=[4],
        local_block_ids=[block_ids] if not remote else None,
        local_full_block_ids=[full_ids] if not remote else None,
        remote_block_ids=[block_ids] if remote else None,
        remote_num_prompt_tokens=8,
    )


def test_converter_registry_uses_configured_dtype_key():
    assert CONVERTER_KEY == 'int8_bf16_fp8_packed'
    assert get_converter(CONVERTER_KEY) is DeepSeekV4Converter
    with pytest.raises(ValueError, match='No heterogeneous KV converter registered'):
        get_converter('unknown')


def test_map_blocks_aligns_different_prefixes_without_relabeling_pages():
    local = _metadata(block_ids=[7], full_ids=[2, 7])
    remote = _metadata(block_ids=[3, 8], full_ids=[], remote=True)
    request = SimpleNamespace(
        local_block_ids=local.local_block_ids,
        local_full_block_ids=local.local_full_block_ids,
        remote_block_ids=remote.remote_block_ids,
        remote_num_prompt_tokens=8,
    )

    assert map_blocks(local, remote, (0, 0), request) == ([7], [8])


def test_map_blocks_rejects_unaligned_page_boundary():
    local = _metadata(block_ids=[7], full_ids=[2, 7])
    remote = _metadata(block_ids=[8], full_ids=[], remote=True)
    remote.layer_block_sizes = [6]
    request = SimpleNamespace(
        local_block_ids=local.local_block_ids,
        local_full_block_ids=local.local_full_block_ids,
        remote_block_ids=remote.remote_block_ids,
        remote_num_prompt_tokens=8,
    )

    with pytest.raises(ValueError, match='Unaligned DSA prefix'):
        map_blocks(local, remote, (0, 0), request)


def test_converter_is_pure_and_does_not_submit_reads():
    target = torch.empty((16, 4, 1, 512), dtype=torch.bfloat16)
    converter = DeepSeekV4Converter({'layer.state': target}, ['layer.state'], [0], 1)

    assert 'engine' not in inspect.signature(DeepSeekV4Converter).parameters
    assert not hasattr(converter, 'engine')
    assert not hasattr(converter, 'transfer_bucket')
    assert 'batch_transfer_sync_read' not in inspect.getsource(DeepSeekV4Converter)


def test_converter_writes_canonical_bf16_rows_from_staging():
    target = torch.zeros((16, 4, 1, 512), dtype=torch.bfloat16)
    source = torch.arange(2 * 512, dtype=torch.bfloat16).view(2, 512)
    converter = DeepSeekV4Converter({'layer.state': target}, ['layer.state'], [0], 1)

    converter.convert([source], target, [(3, 0, 2, 1, 2)])

    torch.testing.assert_close(target[2, 1, 0], source[0])
    torch.testing.assert_close(target[2, 2, 0], source[1])


def test_indexer_conversion_keeps_128_element_canonical_rows():
    target = torch.empty((16, 4, 1, 132), dtype=torch.uint8)
    converter = DeepSeekV4Converter({'layer.state': torch.empty((16, 4, 1, 512), dtype=torch.bfloat16)}, ['layer.state'], [0], 1)
    quant = torch.arange(256, dtype=torch.int16).to(torch.int8).view(2, 128)
    scale = torch.tensor([1.0, 0.5], dtype=torch.float16)

    with patch.object(torch.ops._C_ascend, 'indexer_compress_epilog_v2', create=True) as kernel:
        converter._transfer_indexer(quant, scale, target, [(3, 0, 2, 1, 2)])

    canonical = kernel.call_args.kwargs['x']
    assert canonical.shape == (2, 128)
    torch.testing.assert_close(canonical[0], quant[0].to(torch.bfloat16))
    torch.testing.assert_close(canonical[1], quant[1].to(torch.bfloat16) * 0.5)


def test_indexer_key_and_scale_pair_selects_conversion_before_read():
    target = (
        torch.empty((16, 4, 1, 128), dtype=torch.float8_e4m3fn),
        torch.empty((16, 4, 1, 1), dtype=torch.float32),
    )
    converter = DeepSeekV4Converter(
        {'layer.indexer.k_cache': target}, ['layer.indexer.k_cache'], [0], 1
    )

    assert converter.requires_conversion(
        'layer.indexer.k_cache', [(4, 128), (4, 1)], [512, 8]
    )
    with pytest.raises(ValueError, match='Unsupported indexer source component'):
        converter.requires_conversion(
            'layer.indexer.k_cache', [(4, 128), (4, 1)], [1024, 4]
        )


def test_staging_pool_uses_configured_count_and_batch_size():
    target = torch.empty((16, 4, 1, 512), dtype=torch.bfloat16)
    converter = DeepSeekV4Converter(
        {'layer.k_cache': target},
        ['layer.k_cache'],
        [0],
        1,
        staging_buffer_count=3,
        staging_batch_blocks=2,
    )

    states = [converter.acquire_staging_buffer() for _ in range(3)]
    try:
        assert converter.max_source_rows == 8
        assert converter.registered_size_bytes == 3 * 8 * STAGING_BYTES_PER_ROW
        assert len({state.storage.data_ptr() for state in states}) == 3
    finally:
        for state in states:
            converter.release_staging_buffer(state)


def test_compressor_state_remains_on_direct_transfer_path():
    target = torch.empty((16, 4, 1, 8), dtype=torch.float32)
    converter = DeepSeekV4Converter(
        {'layer.compress_state': target}, ['layer.compress_state'], [0], 1
    )

    assert not converter.requires_conversion('layer.compress_state', [(4, 1, 8)], [128])


def test_attention_cache_uses_fp8_compression_kernel():
    target = torch.empty((16, 4, 1, 608), dtype=torch.float8_e4m3fn)
    converter = DeepSeekV4Converter({'layer.k_cache': target}, ['layer.k_cache'], [0], 1)
    source = torch.zeros((2, 512), dtype=torch.bfloat16)

    assert converter.requires_conversion('layer.k_cache', [(4, 1, 512)], [4096])

    with patch.object(torch.ops.cann_ops_transformer, 'kv_compress_epilog', create=True) as kernel:
        converter.convert([source], target, [(3, 0, 2, 1, 2)])

    assert kernel.call_args.kwargs['x'].shape == (2, 512)
    assert kernel.call_args.kwargs['quant_mode'] == 'fp8_bf16'


def test_staging_config_defaults_and_single_buffer_batching():
    assert HeterogeneousStagingConfig.from_extra_config(None) == HeterogeneousStagingConfig()
    config = HeterogeneousStagingConfig.from_extra_config(
        {'heterogeneous': {'staging_buffer_count': 1, 'staging_batch_blocks': 32}}
    )

    assert config.effective_batch_blocks == 1

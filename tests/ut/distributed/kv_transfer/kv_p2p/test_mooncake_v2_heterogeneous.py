# SPDX-License-Identifier: Apache-2.0
'''Focused tests for direct Mooncake V2 DSA conversion.'''

import inspect
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.converter.deepseek_v4 import (
    CONVERTER_KEY,
    DeepSeekV4Converter,
    map_blocks,
)
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.converter.registry import get_converter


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

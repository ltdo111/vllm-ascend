# SPDX-License-Identifier: Apache-2.0
'''Mooncake V2 transfer and conversion for DeepSeek V4 DSA caches.'''

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass
from threading import Condition
from typing import Any

import torch

from vllm_ascend.attention.utils import combine_cache_components
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.staging_config import (
    DEFAULT_STAGING_BATCH_BLOCKS,
    DEFAULT_STAGING_BUFFER_COUNT,
)

CONVERTER_KEY = 'int8_bf16_fp8_packed'
DSA_KV_WIDTH = 512
INDEXER_KEY_WIDTH = 128
DSA_FP8_ROW_BYTES = 608
STAGING_ALIGNMENT_BYTES = 2 * 1024 * 1024
DSA_KV_ROW_BYTES = DSA_KV_WIDTH * torch.bfloat16.itemsize
INDEXER_CANONICAL_ROW_BYTES = INDEXER_KEY_WIDTH * torch.bfloat16.itemsize
STAGING_BYTES_PER_ROW = DSA_KV_ROW_BYTES + INDEXER_KEY_WIDTH + torch.float16.itemsize


@dataclass
class _StagingBufferState:
    storage: torch.Tensor
    stream: Any | None
    ready_event: Any | None = None


def map_blocks(local: Any, remote: Any, pair: tuple[int, int], request: Any) -> tuple[list[int], list[int]] | None:
    local_index, remote_index = pair
    local_group = local.group_indices[local_index]
    remote_group = remote.group_indices[remote_index]
    local_ids = request.local_block_ids[local_group]
    remote_ids = request.remote_block_ids[remote_group]
    if not local_ids:
        return None
    if not remote_ids:
        raise ValueError(f'Missing source pages for DSA group {remote_group}')

    local_block_size = local.layer_block_sizes[local_index]
    remote_block_size = remote.layer_block_sizes[remote_index]
    local_start = len(request.local_full_block_ids[local_group]) - len(local_ids)
    remote_start = max(
        0,
        (request.remote_num_prompt_tokens + remote_block_size - 1) // remote_block_size - len(remote_ids),
    )
    if len(local_ids) == len(remote_ids) == 1 and local_start == 0:
        remote_start = 0
    start = max(local_start * local_block_size, remote_start * remote_block_size)
    if local_start < 0 or start % local_block_size or start % remote_block_size:
        raise ValueError('Unaligned DSA prefix or sliding-window boundary')

    local_ids = local_ids[start // local_block_size - local_start :]
    remote_ids = remote_ids[start // remote_block_size - remote_start :]
    if not local_ids or not remote_ids:
        raise ValueError('No overlapping physical DSA pages')
    if min(local_ids) < 0 or max(local_ids) >= local.num_blocks:
        raise ValueError('Local DSA physical page ID is out of bounds')
    if min(remote_ids) < 0 or max(remote_ids) >= remote.num_blocks:
        raise ValueError('Remote DSA physical page ID is out of bounds')
    return local_ids, remote_ids


def _iter_row_spans(
    remote_ids: list[int], local_ids: list[int], remote_rows: int, local_rows: int
):
    if remote_rows <= 0 or local_rows <= 0:
        raise ValueError('DSA page row counts must be positive')
    remaining = min(len(remote_ids) * remote_rows, len(local_ids) * local_rows)
    remote_position = 0
    local_position = 0
    while remaining:
        remote_page, remote_offset = divmod(remote_position, remote_rows)
        local_page, local_offset = divmod(local_position, local_rows)
        rows = min(remaining, remote_rows - remote_offset, local_rows - local_offset)
        yield remote_ids[remote_page], remote_offset, local_ids[local_page], local_offset, rows
        remote_position += rows
        local_position += rows
        remaining -= rows


def _source_item_size(name: str, component: int, block_shape: tuple[int, ...], block_len: int) -> int:
    elements = math.prod(block_shape)
    if elements <= 0 or block_len % elements:
        raise ValueError(f'Invalid DSA component byte length for {name}[{component}]')
    item_size = block_len // elements
    if 'indexer.k_cache' in name:
        expected = (torch.int8.itemsize, torch.float16.itemsize)
        if component >= len(expected) or item_size != expected[component]:
            raise ValueError(f'Unsupported indexer source component {name}[{component}]')
    return item_size


class DeepSeekV4Converter:
    '''Convert staged DeepSeek V4 producer rows into consumer cache rows.'''

    converter_key = CONVERTER_KEY

    def __init__(
        self,
        caches: dict[str, Any],
        layer_names: list[str],
        group_indices: list[int],
        group_count: int,
        staging_buffer_count: int = DEFAULT_STAGING_BUFFER_COUNT,
        staging_batch_blocks: int = DEFAULT_STAGING_BATCH_BLOCKS,
    ) -> None:
        if not 1 <= staging_buffer_count <= 32:
            raise ValueError('staging_buffer_count must be within [1, 32]')
        if not 1 <= staging_batch_blocks <= 512:
            raise ValueError('staging_batch_blocks must be within [1, 512]')
        if len(layer_names) != len(group_indices):
            raise ValueError('DSA layer and group metadata lengths do not match')
        self.caches = caches
        self.staging_buffer_count = staging_buffer_count
        self.staging_batch_blocks = staging_batch_blocks
        self.group_sizes = [0] * group_count
        for name, group in zip(layer_names, group_indices, strict=True):
            cache = caches[name]
            tensor = cache[0] if isinstance(cache, (list, tuple)) else cache
            if tensor.ndim < 3 or not 0 <= group < group_count:
                raise ValueError(f'Invalid DSA cache group metadata for {name}')
            self.group_sizes[group] = max(self.group_sizes[group], tensor.shape[1])
        if not self.group_sizes or any(rows <= 0 for rows in self.group_sizes):
            raise ValueError('DSA cache group row metadata is incomplete')

        self.max_batch_rows = max(self.group_sizes) * staging_batch_blocks
        self._buffer_size = self.max_batch_rows * STAGING_BYTES_PER_ROW
        pool_size = self._buffer_size * staging_buffer_count
        first = next(iter(caches.values()))
        if isinstance(first, (list, tuple)):
            first = first[0]
        self._storage = torch.empty(
            pool_size + STAGING_ALIGNMENT_BYTES, dtype=torch.uint8, device=first.device
        )
        offset = (-self._storage.data_ptr()) % STAGING_ALIGNMENT_BYTES
        self.staging = self._storage[offset : offset + pool_size]
        if self.staging.data_ptr() % STAGING_ALIGNMENT_BYTES:
            raise RuntimeError('DSA staging storage is not aligned')
        self._staging_states = []
        for index in range(staging_buffer_count):
            start = index * self._buffer_size
            buffer = self.staging[start : start + self._buffer_size]
            stream = (
                torch.npu.Stream()
                if staging_buffer_count > 1 and first.device.type == 'npu'
                else None
            )
            self._staging_states.append(_StagingBufferState(buffer, stream))
        self._staging_condition = Condition()
        self._staging_free = list(self._staging_states)

    @property
    def registered_base_addr(self) -> int:
        return self.staging.data_ptr()

    @property
    def registered_size_bytes(self) -> int:
        return self.staging.numel()

    @property
    def max_source_rows(self) -> int:
        return self.max_batch_rows

    def acquire_staging_buffer(self) -> _StagingBufferState:
        with self._staging_condition:
            while not self._staging_free:
                self._staging_condition.wait()
            index = next(
                (i for i, state in enumerate(self._staging_free) if state.ready_event is None),
                0,
            )
            state = self._staging_free.pop(index)
            event = state.ready_event
        if event is not None:
            try:
                event.synchronize()
            except Exception:
                with self._staging_condition:
                    self._staging_free.append(state)
                    self._staging_condition.notify()
                raise
            state.ready_event = None
        return state

    def release_staging_buffer(self, state: _StagingBufferState) -> Any | None:
        event = None
        if state.stream is not None:
            event = torch.npu.Event()
            event.record(state.stream)
        elif state.storage.device.type == 'npu':
            _synchronize_device()
        state.ready_event = event
        with self._staging_condition:
            self._staging_free.append(state)
            self._staging_condition.notify()
        return event

    def get_target_cache(self, name: str) -> Any | None:
        return self.caches.get(name)

    def staging_buffers(
        self, name: str, storage: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, ...]:
        storage = self._staging_states[0].storage if storage is None else storage
        if 'indexer.k_cache' in name:
            quant_bytes = self.max_batch_rows * INDEXER_KEY_WIDTH
            scale_start = quant_bytes
            scale_end = scale_start + self.max_batch_rows * torch.float16.itemsize
            return (storage[:quant_bytes], storage[scale_start:scale_end])
        return (storage[: self.max_batch_rows * DSA_KV_ROW_BYTES],)

    def requires_conversion(
        self, name: str, source_shapes: list[tuple[int, ...]], source_lengths: list[int]
    ) -> bool:
        if name not in self.caches:
            return False
        targets = list(self.caches[name]) if isinstance(self.caches[name], (list, tuple)) else [self.caches[name]]
        if len(source_shapes) != len(source_lengths):
            raise ValueError(f'Mooncake component metadata is incomplete for {name}')
        source_sizes = [
            _source_item_size(name, index, shape, length)
            for index, (shape, length) in enumerate(zip(source_shapes, source_lengths, strict=True))
        ]
        if 'indexer.k_cache' in name:
            if source_sizes != [torch.int8.itemsize, torch.float16.itemsize]:
                raise ValueError(f'Unsupported indexer components for {name}: {source_sizes}')
            if len(targets) not in (2, 3):
                raise ValueError(f'Unsupported indexer target components for {name}')
            if (
                targets[0].dtype != torch.float8_e4m3fn
                or targets[1].dtype != torch.float32
                or math.prod(targets[0].shape[2:]) != INDEXER_KEY_WIDTH
                or math.prod(targets[1].shape[2:]) != 1
            ):
                raise ValueError(f'Unsupported indexer target layout for {name}')
            packed_width = INDEXER_KEY_WIDTH + torch.float32.itemsize
            if len(targets) == 3 and math.prod(targets[2].shape[2:]) < packed_width:
                raise ValueError(f'Packed indexer target is too small for {name}')
            return True
        if (
            len(source_sizes) == len(targets) == 1
            and source_sizes[0] == torch.bfloat16.itemsize
            and targets[0].dtype == torch.float8_e4m3fn
        ):
            if math.prod(targets[0].shape[2:]) not in (DSA_KV_WIDTH, DSA_FP8_ROW_BYTES):
                raise ValueError(f'Unsupported DSA target row width for {name}')
            return True
        return False

    def map_blocks(self, local: Any, remote: Any, pair: tuple[int, int], request: Any):
        return map_blocks(local, remote, pair, request)

    def convert(
        self,
        source_buffers: tuple[torch.Tensor, ...] | list[torch.Tensor],
        target_cache: Any,
        spans: list[tuple[int, int, int, int, int]],
        staging_storage: torch.Tensor | None = None,
        stream: Any | None = None,
    ) -> None:
        if not spans:
            return
        sources = tuple(source_buffers)
        targets = tuple(target_cache) if isinstance(target_cache, (list, tuple)) else (target_cache,)
        with torch.npu.stream(stream) if stream is not None else nullcontext():
            if len(sources) == 2 and len(targets) in (2, 3):
                if (
                    targets[0].dtype != torch.float8_e4m3fn
                    or targets[1].dtype != torch.float32
                    or math.prod(targets[0].shape[2:]) != INDEXER_KEY_WIDTH
                    or math.prod(targets[1].shape[2:]) != 1
                ):
                    raise ValueError('Unsupported INT8/FP16 to FP8/FP32 indexer conversion')
                packed = targets[2] if len(targets) == 3 else combine_cache_components(targets[0], targets[1])
                if math.prod(packed.shape[2:]) < INDEXER_KEY_WIDTH + torch.float32.itemsize:
                    raise ValueError('Packed indexer target is too small')
                self._transfer_indexer(sources[0], sources[1], packed, spans, staging_storage)
            elif len(sources) == len(targets) == 1:
                self._transfer_bf16(sources[0], targets[0], spans)
            else:
                raise ValueError('Unsupported DSA source and target components')
        if stream is None and targets[0].device.type == 'npu':
            _synchronize_device()

    def _transfer_bf16(
        self,
        source: torch.Tensor,
        target: torch.Tensor,
        spans: list[tuple[int, int, int, int, int]],
    ) -> None:
        target_width = math.prod(target.shape[2:])
        if target_width not in (DSA_KV_WIDTH, DSA_FP8_ROW_BYTES):
            raise ValueError('Unsupported DSA target row width')
        rows = sum(span[4] for span in spans)
        values = _view_bytes(source, torch.bfloat16, rows * DSA_KV_WIDTH).view(rows, DSA_KV_WIDTH)
        if target.dtype == torch.bfloat16:
            if target_width != DSA_KV_WIDTH:
                raise ValueError('BF16 DSA target must use the canonical row width')
            target.view(-1, target_width).index_copy_(
                0, _slots(spans, target.shape[1], target.device).to(torch.long), values
            )
            return
        if target.dtype != torch.float8_e4m3fn:
            raise ValueError(f'Unsupported DSA target dtype: {target.dtype}')
        if not callable(getattr(torch.ops.cann_ops_transformer, 'kv_compress_epilog', None)):
            raise RuntimeError('Missing kv_compress_epilog kernel')
        torch.ops.cann_ops_transformer.kv_compress_epilog(
            cache=target.view(torch.uint8),
            x=values,
            slot_mapping=_slots(spans, target.shape[1], target.device),
            quant_group_size=64,
            quant_mode='fp8_bf16',
            round_scale=True,
            x_scale=1.0,
        )
    def _transfer_indexer(
        self,
        quant_source: torch.Tensor,
        scale_source: torch.Tensor,
        target: torch.Tensor,
        spans: list[tuple[int, int, int, int, int]],
        staging_storage: torch.Tensor | None = None,
    ) -> None:
        rows = sum(span[4] for span in spans)
        quant = _view_bytes(quant_source, torch.int8, rows * INDEXER_KEY_WIDTH).view(rows, INDEXER_KEY_WIDTH)
        scale = _view_bytes(scale_source, torch.float16, rows)
        if not callable(getattr(torch.ops._C_ascend, 'indexer_compress_epilog_v2', None)):
            raise RuntimeError('Missing indexer_compress_epilog_v2 kernel')
        canonical_offset = self.max_batch_rows * (INDEXER_KEY_WIDTH + torch.float16.itemsize)
        storage = self._staging_states[0].storage if staging_storage is None else staging_storage
        canonical_storage = storage[
            canonical_offset : canonical_offset + rows * INDEXER_CANONICAL_ROW_BYTES
        ]
        canonical = canonical_storage.view(torch.bfloat16).view(rows, INDEXER_KEY_WIDTH)
        batch_tokens = rows
        canonical.copy_(quant.to(torch.float32) * scale.to(torch.float32).view(batch_tokens, 1))
        torch.ops._C_ascend.indexer_compress_epilog_v2(
            indexer_compress_cache=target.view(torch.uint8),
            x=canonical,
            slot_mapping=_slots(spans, target.shape[1], target.device),
            layout=2,
        )

def _view_bytes(source: torch.Tensor, dtype: torch.dtype, elements: int) -> torch.Tensor:
    flat = source.reshape(-1)
    if flat.dtype == dtype:
        if flat.numel() < elements:
            raise ValueError('Staging source buffer is too small')
        return flat[:elements]
    byte_count = elements * torch.tensor([], dtype=dtype).element_size()
    if flat.element_size() != torch.uint8.itemsize or flat.numel() < byte_count:
        raise ValueError('Staging source buffer has an incompatible dtype or size')
    return flat[:byte_count].view(dtype)


def _synchronize_device() -> None:
    if hasattr(torch, 'npu'):
        torch.npu.current_stream().synchronize()


def _span_batches(spans: list[tuple[int, int, int, int, int]], max_rows: int):
    batch = []
    batch_rows = 0
    for span in spans:
        remaining = span[4]
        remote_offset = span[1]
        local_offset = span[3]
        while remaining:
            rows = min(remaining, max_rows - batch_rows)
            batch.append((span[0], remote_offset, span[2], local_offset, rows))
            remaining -= rows
            remote_offset += rows
            local_offset += rows
            batch_rows += rows
            if batch_rows == max_rows:
                yield batch
                batch = []
                batch_rows = 0
    if batch:
        yield batch


def _slots(spans: list[tuple[int, int, int, int, int]], block_size: int, device: torch.device) -> torch.Tensor:
    slot_ranges = [
        torch.arange(local_block * block_size + local_offset, local_block * block_size + local_offset + rows,
                     dtype=torch.int32, device=device)
        for _, _, local_block, local_offset, rows in spans
    ]
    return slot_ranges[0] if len(slot_ranges) == 1 else torch.cat(slot_ranges)

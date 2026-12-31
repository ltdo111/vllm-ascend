'''Registered cache converters for Mooncake V2.'''

from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.converter.deepseek_v4 import (
    CONVERTER_KEY,
    DeepSeekV4Converter,
)

BUILTIN_CONVERTERS = {CONVERTER_KEY: DeepSeekV4Converter}


def get_converter(converter_key: str) -> type[DeepSeekV4Converter]:
    try:
        return BUILTIN_CONVERTERS[converter_key]
    except KeyError as exc:
        raise ValueError(f'No heterogeneous KV converter registered for {converter_key!r}') from exc

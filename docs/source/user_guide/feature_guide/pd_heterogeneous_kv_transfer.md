# PD Heterogeneous KV Transfer

MooncakeConnectorV2 can transfer a Prefill (P) KV cache to a Decode (D) worker
using a different DeepSeek V4 cache representation. The P and D services must
enable the converter and use the same `covert_key`.

## Configuration

Set these fields in `kv_connector_extra_config` on both services:

```json
{
  "enable_heterogeneous_kv_transfer": true,
  "covert_key": "int8_bf16_fp8_packed"
}
```

The key identifies the P-side `int8_bf16` cache and the D-side `fp8_packed`
cache. The converter must be registered on the D worker. Missing or different
keys fail the metadata handshake before KV transfer begins.

## Transfer Flow

The producer publishes `pd_heterogeneous_covertKey` in the existing Mooncake
metadata. It does not send a separate layout description. The consumer reuses
the normal V2 cache metadata and maps the request's source and destination pages.
MooncakeConnectorV2 aggregates compatible cache ranges into the normal batch
READ path. For an explicitly supported heterogeneous pair, it submits READs to
the converter's registered staging buffers and then invokes the converter to
materialize the D-side cache. The converter performs no Mooncake READ itself.

The supported path requires paired layers to use the same cache group and
unsharded, unscaled pages. Unsupported cache components fail before their
conversion is submitted. Conversion failures are not retried as direct DMA.

## Accuracy Validation

Converter numerics are covered by
`tests/ut/distributed/kv_transfer/kv_p2p/test_heterogeneous_indexer_precision.py`.
The test extracts the indexer dequantization expression and compares it with an
FP64 reference over every INT8 value across the FP16 scale range. The scale is
multiplied in FP32 and rounded once at the final BF16 write-back.

The end-to-end check runs an A2 Prefill (W8A8) to A5 Decode (FP8, MTP enabled)
deployment of `DeepSeek-V4-Flash-w8a8-mtp` through the OpenAI-compatible chat
endpoint:

```bash
ais_bench --models vllm_api_general_chat --datasets gpqa_gen_0_shot_str
ais_bench --models vllm_api_general_chat --datasets aime2026_gen_0_shot_str
```

| Dataset | Version | Metric | Mode | Score |
| --- | --- | --- | --- | --- |
| GPQA_diamond | 07ea2e | accuracy | gen | 88.38 |
| aime2026 | a9b1e7 | accuracy | gen | 96.67 |

The two sides use different weights: Prefill runs W8A8 while Decode runs FP8.
These results are a business-level reference, not a bitwise golden. Compare at
dataset-accuracy level before attributing a gap to the transfer path.

# vLLM v1 Engine — CPU Memory Leak Fix

## Project Overview

This is the [vLLM](https://github.com/vllm-project/vllm) source code repository.
The primary work here addresses the CPU memory leak reported in
[vllm-project/vllm#15294](https://github.com/vllm-project/vllm/issues/15294).

## What Was Fixed

### Root Cause
After every completed or aborted request, the v1 engine's `RequestState` object
held large memory buffers alive longer than necessary:

| Buffer | Type | Size |
|---|---|---|
| `prompt_token_ids` | `list[int]` | Proportional to prompt length |
| `prompt_embeds` | `torch.Tensor` | Large for multimodal inputs |
| `detokenizer.token_ids` | `list[int]` | All generated token IDs |
| `detokenizer.tokens` (Slow path) | `list[str]` | All token strings, prompt + output |
| `detokenizer.stream` (Fast path) | `DecodeStream` | Prompt-primed internal buffer |
| `detokenizer.output_text` | `str` | Full decoded output string |
| `logprobs_processor.logprobs` | `SampleLogprobs` | Logprob dicts per token |
| `logprobs_processor.prompt_logprobs` | `PromptLogprobs` | Prompt logprob dicts |

These were only freed when the Python GC eventually collected `RequestState`.
Under sustained load, GC lagged behind and memory grew continuously.

### Files Changed

#### `vllm/v1/engine/output_processor.py`
- Added `RequestState._release_memory()`: explicitly nulls out all large buffers
- Called from `process_outputs()` after stats+tracing are complete (normal finish)
- Called from `abort_requests()` after the abort output is enqueued (abort path)

#### `vllm/v1/engine/detokenizer.py`
- Added `IncrementalDetokenizer.free_resources()`: clears `token_ids` list (base)
- Added `BaseIncrementalDetokenizer.free_resources()`: also clears `output_text`
- Added `SlowIncrementalDetokenizer.free_resources()`: also clears `tokens` string list
- Added `FastIncrementalDetokenizer.free_resources()`: resets the `DecodeStream`

### Call Order (process_outputs normal-finish path)
```
make_request_output()          # uses prompt_token_ids, detokenizer, logprobs
queue.put(request_output)      # consumer generator receives output
_finish_request()              # removed from request_states dict
_update_stats_from_finished()  # uses prompt_len (not prompt_token_ids)
do_tracing()                   # uses prompt_token_ids, prompt_embeds
req_state._release_memory()    # NOW safe to clear everything
```

## Running the Validator

```bash
nix-shell -p python3 --run 'python3 validate_fixes.py'
```

The validator checks:
1. All modified files parse cleanly
2. `_release_memory` is present in `output_processor.py`
3. `free_resources` is present in `detokenizer.py`

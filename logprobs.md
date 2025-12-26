# Spec: Adding Logprobs and Prompt Logprobs on TPU Inference

## Execution Flow: Normal Path (Non-Disaggregated)

The **normal path** (when `PREFILL_SLICES` / `DECODE_SLICES` are NOT set) uses the standard vLLM engine core:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                      vllm/v1/engine/core.py (EngineCore.step)               │
│                                                                             │
│  # Lines 360-366                                                            │
│  scheduler_output = self.scheduler.schedule()                               │
│  future = self.model_executor.execute_model(scheduler_output, non_block=True)│
│  grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)     │
│  model_output = future.result()                                             │
│                                                                             │
│  if model_output is None:  # <-- execute_model returns None for generation │
│      model_output = self.model_executor.sample_tokens(grammar_output)       │
│                                                                             │
│  engine_core_outputs = self.scheduler.update_from_output(...)               │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                 vllm/v1/executor/uniproc_executor.py (UniProcExecutor)      │
│                                                                             │
│  def execute_model(scheduler_output, non_block):                            │
│      return self.collective_rpc("execute_model", args=(scheduler_output,))  │
│                                                                             │
│  def sample_tokens(grammar_output, non_block):                              │
│      return self.collective_rpc("sample_tokens", args=(grammar_output,))    │
│                                                                             │
│  # collective_rpc calls run_method(self.driver_worker, method, args, ...)   │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      vllm/v1/worker/tpu_worker.py (TPUWorker)               │
│                                                                             │
│  # Lines 257-260                                                            │
│  def execute_model(self, scheduler_output):                                 │
│      return self.model_runner.execute_model(scheduler_output)               │
│                                                                             │
│  # Lines 254-255                                                            │
│  def sample_tokens(self, grammar_output):                                   │
│      return self.model_runner.sample_tokens(grammar_output)                 │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      tpu_runner.py (TPUModelRunner)                         │
│                                                                             │
│  PHASE 1: execute_model()                                                   │
│  ─────────────────────────                                                  │
│  def execute_model(scheduler_output, intermediate_tensors):                 │
│      _, output = self._execute_model(scheduler_output)                      │
│      return output  # Returns None for generation, stores state             │
│                                                                             │
│  def _execute_model(...):                                                   │
│      # 1. Update states from scheduler                                      │
│      # 2. Prepare inputs (input_ids, positions, attn_metadata)              │
│      # 3. Run forward pass: model_fn() → hidden_states                      │
│      # 4. For pooling: return ModelRunnerOutput directly                    │
│      # 5. For generation: select hidden states, compute logits, store state │
│      self.execute_model_state = ExecuteModelState(...)                      │
│      return attn_metadata, None  # <-- Returns None!                        │
│                                                                             │
│  ─────────────────────────────────────────────────────────────────────────  │
│                                                                             │
│  PHASE 2: sample_tokens()                                                   │
│  ─────────────────────────                                                  │
│  def sample_tokens(grammar_output):                                         │
│      # 1. Retrieve stored state from execute_model_state                    │
│      # 2. Apply grammar constraints (if any)                                │
│      # 3. Call _sample_from_logits()                                        │
│                                                                             │
│  def _sample_from_logits(...):                                              │
│      # 1. Sample next tokens                                                │
│      # 2. Compute sampled token logprobs (if requested)  ✅                 │
│      # 3. prompt_logprobs_dict = {req_id: None}  ❌ NOT IMPLEMENTED         │
│      # 4. Return ModelRunnerOutput                                          │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Disaggregated Path (Optional)

When `PREFILL_SLICES` and `DECODE_SLICES` environment variables are set, a different code path is used:
- `DisaggEngineCore` replaces `EngineCore`
- Separate `_prefill_engines` and `_decode_engines` are created
- `_DisaggOrchestrator` manages coordination with separate threads
- **But the underlying TPUModelRunner code is the same**

---

## Exception: Pooling/Embedding Models (Direct Return Pattern)

For **pooling models**, `_execute_model()` returns `ModelRunnerOutput` **directly** (not `None`), bypassing `sample_tokens()` entirely:

```python
# In _execute_model() - line ~774-795
if self.is_pooling_model:
    # Uses FULL hidden_states (before _select_from_array_fn)
    raw_pooler_output = pool(hidden_states, pooling_metadata, self.pooler)
    
    model_runner_output = ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[],  # No sampling for embedding models
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=pooler_output,  # Embeddings go here
        ...
    )
    return attn_metadata, model_runner_output  # <-- Returns directly!
```

This works because the caller checks:
```python
model_output = future.result()
if model_output is None:  # <-- Pooling returns non-None, so this is skipped
    model_output = model_executor.sample_tokens(grammar_output)
```

**Key Insight for Prompt Logprobs:** The pooling model pattern shows that you can use **full hidden_states** (before `_select_from_array_fn`) within `_execute_model()`. For prompt logprobs, we need to preserve these full hidden states and pass them to `_sample_from_logits()`.

---

## Overview

The current TPU inference implementation has **partial logprobs support** (sampled token logprobs during decode), but **prompt logprobs are not implemented**. This spec outlines how to add full prompt logprobs support.

---

## Current State

### What's Already Implemented

1. **Sample Logprobs (Decode Phase)** - ✅ Implemented
   - `tpu_inference/layers/jax/sample/sampling.py`:
     - `compute_logprobs(logits)` - computes log softmax
     - `gather_logprobs(logprobs, token_ids, num_logprobs)` - gathers top-k + sampled token logprobs
   - `tpu_runner.py` line 875-879: computes logprobs during sampling if `tpu_sampling_metadata.logprobs` is True
   - `input_batch.py` tracks `num_logprobs: dict[str, int]` per request

2. **Prompt Logprobs** - ❌ Not Implemented
   - `prompt_logprobs_dict` is always set to `{req_id: None}` (lines 913-915, 1024)
   - No computation of logprobs for prompt tokens
   - **Root cause**: `hidden_states` are selected (only last position per request) before being stored in `ExecuteModelState`:
     ```python
     # Line ~797 - hidden_states LOSES full positions here!
     hidden_states = self._select_from_array_fn(hidden_states, logits_indices)
     logits = self.compute_logits_fn(self.state, hidden_states, lora_metadata)
     
     self.execute_model_state = ExecuteModelState(
         hidden_states=hidden_states,  # <-- Only last positions, not full!
         ...
     )
     ```
   - Compare to pooling model which uses `hidden_states` BEFORE selection (line ~774)

---

## How GPU Does It (Reference: `vllm/v1/worker/gpu/model_runner.py`)

### Key Insight: Prompt Logprobs Use Full Hidden States

The GPU implementation computes prompt logprobs **after the forward pass** using the **full hidden states** from prefill. Here's the key flow:

```python
# In sample_tokens() - line 962
prompt_logprobs_dict = self.compute_prompt_logprobs(hidden_states, input_batch)
```

### GPU Prompt Logprobs Logic (lines 649-746)

1. **Check which requests need prompt logprobs**:
   ```python
   needs_prompt_logprobs = self.req_states.needs_prompt_logprobs[idx_mapping_np]
   ```

2. **Only compute for prefill phase** (when processing prompt tokens):
   ```python
   computed_prefill = self.req_states.num_computed_prefill_tokens[idx_mapping_np]
   includes_prompt = computed_prefill < prompt_lens - 1
   ```

3. **Shift token IDs** - logprobs at position i predict token at position i+1:
   ```python
   token_ids = torch.empty_like(input_batch.input_ids[:n])
   token_ids[: n - 1] = input_batch.input_ids[1:n]  # Shift by 1
   token_ids[n - 1] = 0  # Last position set to 0
   ```

4. **Handle chunked prompts** - get next prompt token from prefill buffer:
   ```python
   if is_prompt_chunked[i]:
       next_prompt_token = prefill_token_ids[req_idx, pos_after_step[i]]
       token_ids[idx] = next_prompt_token
   ```

5. **Compute in chunks** (for memory efficiency):
   ```python
   # compute_prompt_logprobs() in logprob.py lines 142-167
   CHUNK_SIZE = 1024
   for start_idx in range(0, prompt_token_ids.shape[0], CHUNK_SIZE):
       prompt_logits = logits_fn(prompt_hidden_states[start_idx:end_idx])
       prompt_logprobs = compute_topk_logprobs(prompt_logits, 0, token_ids[...])
   ```

6. **Accumulate across chunked prefill**:
   ```python
   # Store in-progress logprobs in ExtraData
   @dataclass
   class ExtraData:
       in_progress_prompt_logprobs: list[LogprobsTensors] = field(default_factory=list)
   
   if is_prompt_chunked[i]:
       prompt_logprobs_list.append(logprobs)  # Don't return yet
   else:
       # Merge all chunks
       logprobs = LogprobsTensors(
           logprob_token_ids=torch.cat([x.logprob_token_ids for x in chunks]),
           logprobs=torch.cat([x.logprobs for x in chunks]),
           selected_token_ranks=torch.cat([x.selected_token_ranks for x in chunks]),
       )
   ```

---

## Required Changes for TPU

### 1. Track Prompt Logprobs Requests

**File: `tpu_inference/runner/input_batch.py`**

```python
# Add to InputBatch.__init__()
self.num_prompt_logprobs: dict[str, int] = {}
self.in_progress_prompt_logprobs: dict[str, list] = {}  # For chunked prefill

# Add to InputBatch.add_request()
if sampling_params.prompt_logprobs is not None:
    self.num_prompt_logprobs[req_id] = sampling_params.prompt_logprobs

# Add to InputBatch.remove_request()
self.num_prompt_logprobs.pop(req_id, None)
self.in_progress_prompt_logprobs.pop(req_id, None)

# Add property
@property
def max_num_prompt_logprobs(self) -> Optional[int]:
    return max(self.num_prompt_logprobs.values()) if self.num_prompt_logprobs else None
```

---

### 2. Track Prefill State in CachedRequestState

**File: `tpu_inference/runner/input_batch.py`**

```python
@dataclass
class CachedRequestState(NewRequestData):
    output_token_ids: Optional[list[int]] = None
    generator: Optional[Any] = None
    mrope_positions: Optional[jax.Array] = None
    mrope_position_delta: Optional[int] = None
    num_computed_prefill_tokens: int = 0  # NEW: Track prefill progress
```

---

### 3. Compute Prompt Logprobs in TPUModelRunner

**File: `tpu_inference/runner/tpu_runner.py`**

Key point: Use **full hidden states** from prefill (before `_select_from_array_fn`).

```python
def _compute_prompt_logprobs(
    self,
    scheduler_output: VllmSchedulerOutput,
    hidden_states: jax.Array,  # Full hidden states, NOT selected
    input_ids: jax.Array,
    attn_metadata: AttentionMetadata,
) -> dict[str, LogprobsTensors | None]:
    """
    Compute prompt logprobs for requests that need them.
    
    Key insight from GPU implementation:
    - Logprobs at position i predict token at position i+1
    - So we shift input_ids by 1 and compute logits for hidden_states[:-1]
    """
    prompt_logprobs_dict: dict[str, LogprobsTensors | None] = {}
    num_reqs = self.input_batch.num_reqs
    
    # Initialize all to None
    for req_id in self.input_batch.req_ids[:num_reqs]:
        prompt_logprobs_dict[req_id] = None
    
    # Check if any request needs prompt logprobs
    needs_any = False
    for req_id in self.input_batch.req_ids[:num_reqs]:
        if req_id in self.input_batch.num_prompt_logprobs:
            req_state = self.requests[req_id]
            # Only during prefill (processing prompt tokens)
            if req_state.num_computed_tokens < req_state.num_prompt_tokens:
                needs_any = True
                break
    
    if not needs_any:
        return prompt_logprobs_dict
    
    query_start_loc = attn_metadata.query_start_loc_cpu
    
    for i, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
        if req_id not in self.input_batch.num_prompt_logprobs:
            continue
        
        req_state = self.requests[req_id]
        num_prompt_logprobs = self.input_batch.num_prompt_logprobs[req_id]
        num_scheduled = scheduler_output.num_scheduled_tokens[req_id]
        
        # Skip if past prefill phase
        if req_state.num_computed_tokens >= req_state.num_prompt_tokens:
            continue
        
        # Get token range for this request
        start_idx = query_start_loc[i]
        end_idx = query_start_loc[i + 1]
        num_tokens = end_idx - start_idx
        
        if num_tokens <= 1:
            continue  # Need at least 2 tokens
        
        # Extract hidden states for this request
        req_hidden_states = hidden_states[start_idx:end_idx]
        
        # Shift token IDs: logprobs at position i predict token at position i+1
        # We need tokens[1:end] as targets
        req_input_ids = input_ids[start_idx:end_idx]
        target_token_ids = req_input_ids[1:]  # Shift by 1
        
        # Check if this is a chunked prefill
        pos_after_step = req_state.num_computed_tokens + num_scheduled
        is_chunked = pos_after_step < req_state.num_prompt_tokens
        
        if is_chunked:
            # For chunked prefill, we need the next prompt token
            # which isn't in current input_ids
            next_token = req_state.prompt_token_ids[pos_after_step]
            # Append it to target tokens
            target_token_ids = jnp.concatenate([
                target_token_ids,
                jnp.array([next_token], dtype=jnp.int32)
            ])
            compute_hidden = req_hidden_states  # Use all positions
        else:
            # Last chunk: use hidden_states[:-1] since last position is for sampling
            compute_hidden = req_hidden_states[:-1]
        
        # Compute logits in chunks for memory efficiency
        chunk_logprobs = self._compute_prompt_logprobs_chunked(
            compute_hidden,
            target_token_ids,
            num_prompt_logprobs,
        )
        
        # Handle chunked prefill accumulation
        if is_chunked:
            # Store for later
            if req_id not in self.input_batch.in_progress_prompt_logprobs:
                self.input_batch.in_progress_prompt_logprobs[req_id] = []
            self.input_batch.in_progress_prompt_logprobs[req_id].append(chunk_logprobs)
            # Don't return yet
        else:
            # Final chunk - merge all accumulated logprobs
            if req_id in self.input_batch.in_progress_prompt_logprobs:
                all_chunks = self.input_batch.in_progress_prompt_logprobs.pop(req_id)
                all_chunks.append(chunk_logprobs)
                # Concatenate all chunks
                final_logprobs = LogprobsTensors(
                    logprob_token_ids=jnp.concatenate(
                        [c.logprob_token_ids for c in all_chunks], axis=0
                    ),
                    logprobs=jnp.concatenate(
                        [c.logprobs for c in all_chunks], axis=0
                    ),
                    selected_token_ranks=jnp.concatenate(
                        [c.selected_token_ranks for c in all_chunks], axis=0
                    ),
                )
                prompt_logprobs_dict[req_id] = final_logprobs
            else:
                prompt_logprobs_dict[req_id] = chunk_logprobs
    
    return prompt_logprobs_dict


PROMPT_LOGPROBS_CHUNK_SIZE = 1024

def _compute_prompt_logprobs_chunked(
    self,
    hidden_states: jax.Array,
    target_token_ids: jax.Array,
    num_prompt_logprobs: int,
) -> LogprobsTensors:
    """Compute prompt logprobs in chunks to avoid OOM on long prompts."""
    all_logprob_token_ids = []
    all_logprobs = []
    all_ranks = []
    
    num_tokens = hidden_states.shape[0]
    
    for start_idx in range(0, num_tokens, PROMPT_LOGPROBS_CHUNK_SIZE):
        end_idx = min(start_idx + PROMPT_LOGPROBS_CHUNK_SIZE, num_tokens)
        
        chunk_hidden = hidden_states[start_idx:end_idx]
        chunk_tokens = target_token_ids[start_idx:end_idx]
        
        # Compute logits for this chunk
        chunk_logits = self.compute_logits_fn(
            self.state,
            chunk_hidden,
            None,  # lora_metadata
        )
        
        # Compute logprobs
        chunk_log_probs = compute_logprobs(chunk_logits)
        
        # Gather top-k + target token logprobs
        chunk_result = gather_logprobs(
            chunk_log_probs,
            chunk_tokens,
            num_prompt_logprobs,
        )
        
        all_logprob_token_ids.append(chunk_result.logprob_token_ids)
        all_logprobs.append(chunk_result.logprobs)
        all_ranks.append(chunk_result.selected_token_ranks)
    
    # Concatenate results
    if len(all_logprobs) == 1:
        return LogprobsTensors(
            logprob_token_ids=all_logprob_token_ids[0],
            logprobs=all_logprobs[0],
            selected_token_ranks=all_ranks[0],
        )
    
    return LogprobsTensors(
        logprob_token_ids=jnp.concatenate(all_logprob_token_ids, axis=0),
        logprobs=jnp.concatenate(all_logprobs, axis=0),
        selected_token_ranks=jnp.concatenate(all_ranks, axis=0),
    )
```

---

### 4. Integrate into _execute_model and _sample_from_logits

**File: `tpu_inference/runner/tpu_runner.py`**

**Key Insight:** For pooling models, you already return `ModelRunnerOutput` directly from `_execute_model()` using **full hidden_states**. For generation with prompt logprobs, we need a similar approach - store the full hidden states.

**Current code (line ~797):**
```python
# After _select_from_array_fn, hidden_states only has last positions
hidden_states = self._select_from_array_fn(hidden_states, logits_indices)
logits = self.compute_logits_fn(self.state, hidden_states, lora_metadata)

self.execute_model_state = ExecuteModelState(
    hidden_states=hidden_states,  # <-- Only selected (last) positions!
    ...
)
```

**Modified code:**
```python
# IMPORTANT: Keep full hidden states for prompt logprobs (like pooling model does)
full_hidden_states = hidden_states

# Select hidden states for sampling (last position per request)
hidden_states = self._select_from_array_fn(hidden_states, logits_indices)
logits = self.compute_logits_fn(self.state, hidden_states, lora_metadata)

self.execute_model_state = ExecuteModelState(
    scheduler_output=scheduler_output,
    attn_metadata=attn_metadata,
    input_ids=input_ids,
    hidden_states=hidden_states,
    logits=logits,
    aux_hidden_states=aux_hidden_states,
    spec_decode_metadata=spec_decode_metadata,
    kv_connector_output=kv_connector_output,
    logits_indices_selector=logits_indices_selector,
    full_hidden_states=full_hidden_states,  # NEW: for prompt logprobs
)
```

Update `ExecuteModelState` dataclass (line ~150):

```python
@dataclass
class ExecuteModelState:
    """Ephemeral cached state transferred between execute_model() and
    sample_tokens(), after execute_model() returns None."""

    scheduler_output: "VllmSchedulerOutput"
    attn_metadata: AttentionMetadata
    input_ids: Optional[jax.Array]
    hidden_states: jax.Array
    logits: jax.Array
    aux_hidden_states: Optional[jax.Array]
    spec_decode_metadata: Optional[SpecDecodeMetadata]
    kv_connector_output: Optional[KVConnectorOutput]
    logits_indices_selector: Optional[List[int]] = None
    full_hidden_states: Optional[jax.Array] = None  # NEW: for prompt logprobs
```

Modify `sample_tokens()` to retrieve full_hidden_states:

```python
def sample_tokens(self, grammar_output: "GrammarOutput | None"):
    # ... existing code ...
    (scheduler_output, attn_metadata, input_ids, hidden_states, logits,
     aux_hidden_states, spec_decode_metadata, kv_connector_output,
     logits_indices_selector, full_hidden_states) = (  # ADD full_hidden_states
         self.execute_model_state.scheduler_output,
         # ... etc ...
         self.execute_model_state.full_hidden_states)  # NEW
    
    # Pass to _sample_from_logits
    return self._sample_from_logits(..., full_hidden_states=full_hidden_states)
```

Modify `_sample_from_logits()` signature and body:

```python
def _sample_from_logits(
    self,
    scheduler_output: "VllmSchedulerOutput",
    attn_metadata: AttentionMetadata,
    input_ids: Optional[jax.Array],
    hidden_states: jax.Array,
    logits: jax.Array,
    aux_hidden_states: Optional[jax.Array],
    spec_decode_metadata: Optional[SpecDecodeMetadata],
    kv_connector_output: Optional[KVConnectorOutput],
    logits_indices_selector: Optional[List[int]] = None,
    full_hidden_states: Optional[jax.Array] = None,  # NEW parameter
) -> ModelRunnerOutput | AsyncTPUModelRunnerOutput:
    
    # ... existing sampling code ...
    
    # Replace the hardcoded None with actual computation
    # OLD CODE (line 913-915):
    # prompt_logprobs_dict = {}
    # for req_id in self.input_batch.req_ids[:num_reqs]:
    #     prompt_logprobs_dict[req_id] = None
    
    # NEW CODE:
    prompt_logprobs_dict = self._compute_prompt_logprobs(
        scheduler_output,
        full_hidden_states,
        input_ids,
        attn_metadata,
    )
    
    return ModelRunnerOutput(
        ...
        prompt_logprobs_dict=prompt_logprobs_dict,  # Now populated!
        ...
    )
```

---

## Data Flow Summary

```
                    PREFILL PHASE
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│  Forward Pass: model_fn() produces hidden_states       │
│  Shape: (num_prefill_tokens, hidden_size)              │
│                                                         │
│  These are the hidden states for ALL prompt positions   │
└─────────────────────────────────────────────────────────┘
                         │
          ┌──────────────┴──────────────┐
          │                             │
          ▼                             ▼
┌──────────────────────┐    ┌──────────────────────────────┐
│ For Sampling:        │    │ For Prompt Logprobs:         │
│ Select last position │    │ Use full hidden_states       │
│ per request          │    │                              │
│                      │    │ Shift tokens by 1:           │
│ hidden[logits_idx]   │    │ logprobs[i] predicts tok[i+1]│
│         │            │    │                              │
│         ▼            │    │ Compute logits in chunks     │
│ compute_logits()     │    │ (1024 tokens at a time)      │
│         │            │    │                              │
│         ▼            │    │ compute_logits_fn()          │
│    sample()          │    │ compute_logprobs()           │
│         │            │    │ gather_logprobs()            │
│         ▼            │    │                              │
│   next_tokens        │    │ Accumulate across chunks     │
└──────────────────────┘    └──────────────────────────────┘
                                        │
                                        ▼
                    ┌───────────────────────────────────────┐
                    │ If chunked prefill:                   │
                    │   Store in in_progress_prompt_logprobs│
                    │   Wait for final chunk                │
                    │                                       │
                    │ If final chunk:                       │
                    │   Concatenate all chunks              │
                    │   Return in prompt_logprobs_dict      │
                    └───────────────────────────────────────┘
                                        │
                                        ▼
                    ┌───────────────────────────────────────┐
                    │ ModelRunnerOutput.prompt_logprobs_dict│
                    │ {req_id: LogprobsTensors(...)}        │
                    └───────────────────────────────────────┘
                                        │
                                        ▼
                    ┌───────────────────────────────────────┐
                    │ Engine's LogprobsProcessor            │
                    │ _update_prompt_logprobs()             │
                    │ (Already implemented in vLLM)         │
                    └───────────────────────────────────────┘
```

---

## Key Differences from Sampled Logprobs

| Aspect | Sampled Logprobs | Prompt Logprobs |
|--------|-----------------|-----------------|
| When computed | During decode | During prefill |
| Hidden states | Only last position | All positions |
| Token IDs | Sampled tokens | Shifted prompt tokens (tok[i+1]) |
| Memory concern | Small (1 per request) | Large (all prompt tokens) |
| Chunking | Not needed | Required for long prompts |

---

## Files to Modify

| File | Changes |
|------|---------|
| `tpu_inference/runner/input_batch.py` | Add `num_prompt_logprobs`, `in_progress_prompt_logprobs` |
| `tpu_inference/runner/tpu_runner.py` | Add `_compute_prompt_logprobs()`, `_compute_prompt_logprobs_chunked()`, update `ExecuteModelState`, modify `_execute_model()` and `_sample_from_logits()` |
| `tpu_inference/runner/compilation_manager.py` | Precompile prompt logprobs functions |

---

## Testing

```python
def test_prompt_logprobs():
    """Test that prompt logprobs are correctly computed."""
    llm = LLM(model="meta-llama/Llama-3.2-1B")
    
    sampling_params = SamplingParams(
        max_tokens=10,
        prompt_logprobs=5,  # Request top-5 logprobs for each prompt token
    )
    
    outputs = llm.generate(["Hello, how are you today?"], sampling_params)
    
    # Verify prompt logprobs are returned
    assert outputs[0].prompt_logprobs is not None
    # First position is None (no preceding context)
    assert outputs[0].prompt_logprobs[0] is None
    # Remaining positions have logprobs
    for pos_logprobs in outputs[0].prompt_logprobs[1:]:
        assert pos_logprobs is not None
        assert len(pos_logprobs) <= 6  # top-5 + actual token
```

---

## Performance Considerations

1. **Memory**: Full hidden states must be kept during prefill. For very long prompts, this can be significant. Chunked computation mitigates OOM.

2. **Latency**: Additional `compute_logits_fn` calls for all prompt positions. This is inherently expensive but only happens during prefill.

3. **Compilation**: Pre-compile the chunked logprobs computation with expected shapes to avoid JIT overhead.

# vLLM TPU Execution Path: /v1/completions Request Flow

This document traces the complete execution path for a `/v1/completions` request in vLLM with TPU backend, from API request to model execution and response.

---

## Overview Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              API Layer                                       │
│  FastAPI Router → OpenAIServingCompletion.create_completion()               │
└────────────────────────────────┬────────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           Engine Client                                      │
│  AsyncLLM.generate() → adds request to EngineCore                           │
└────────────────────────────────┬────────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           EngineCore                                         │
│  Scheduler.schedule() → SchedulerOutput                                      │
└────────────────────────────────┬────────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           Executor                                           │
│  Executor.execute_model() → TPUWorker.execute_model()                       │
└────────────────────────────────┬────────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                        TPU Model Runner                                      │
│  TPUModelRunner.execute_model() → Forward Pass → sample_tokens()            │
└────────────────────────────────┬────────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         Output Processing                                    │
│  OutputProcessor → RequestOutput → CompletionResponse                        │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Step 1: API Endpoint Handler

### File: `/packages/vllm/vllm/entrypoints/openai/api_server.py`

**Function:** `create_completion()` (Lines 527-560)

```python
@router.post("/v1/completions", ...)
@with_cancellation
@load_aware_call
async def create_completion(request: CompletionRequest, raw_request: Request):
    handler = completion(raw_request)  # Gets OpenAIServingCompletion instance
    generator = await handler.create_completion(request, raw_request)
    # Returns JSONResponse or StreamingResponse
```

**Data Passed:**
- `request: CompletionRequest` - Contains prompt, sampling params (temperature, max_tokens, etc.)
- `raw_request: Request` - FastAPI request object with headers, metadata

---

## Step 2: Serving Layer - Request Processing

### File: `/packages/vllm/vllm/entrypoints/openai/serving_completion.py`

**Class:** `OpenAIServingCompletion`

**Function:** `create_completion()` (Lines 84-324)

```python
async def create_completion(
    self,
    request: CompletionRequest,
    raw_request: Request | None = None,
) -> AsyncGenerator[str, None] | CompletionResponse | ErrorResponse:
    # 1. Generate request ID
    request_id = f"cmpl-{self._base_request_id(raw_request, request.request_id)}"
    
    # 2. Get tokenizer and render prompt
    tokenizer = await self.engine_client.get_tokenizer()
    engine_prompts = await renderer.render_prompt_and_embeds(...)
    
    # 3. Create sampling params
    sampling_params = request.to_sampling_params(max_tokens, ...)
    
    # 4. Process inputs into EngineCoreRequest
    engine_request, tokenization_kwargs = await self._process_inputs(
        request_id_item, engine_prompt, sampling_params, ...
    )
    
    # 5. Call engine to generate
    generator = self.engine_client.generate(
        engine_request, sampling_params, request_id_item, ...
    )
```

**Data Passed to Engine:**
- `EngineCoreRequest` - Contains:
  - `request_id: str`
  - `prompt_token_ids: list[int]`
  - `sampling_params: SamplingParams`
  - `arrival_time: float`
  - `lora_request: LoRARequest | None`

---

## Step 3: Engine Client (AsyncLLM)

### File: `/packages/vllm/vllm/v1/engine/async_llm.py`

**Class:** `AsyncLLM` (implements `EngineClient`)

**Function:** `generate()` (Lines 360-473)

```python
async def generate(
    self,
    prompt: EngineCoreRequest | PromptType,
    sampling_params: SamplingParams,
    request_id: str,
    ...
) -> AsyncGenerator[RequestOutput, None]:
    # 1. Add request to queue
    q = await self.add_request(
        request_id, prompt, sampling_params, ...
    )
    
    # 2. Yield outputs from queue (populated by output_handler)
    while not finished:
        out = q.get_nowait() or await q.get()
        finished = out.finished
        yield out
```

**Function:** `add_request()` (Lines 264-336)

```python
async def add_request(self, request_id, prompt, params, ...) -> RequestOutputCollector:
    # 1. Process inputs if not already EngineCoreRequest
    request = self.input_processor.process_inputs(
        request_id, prompt, params, ...
    )
    
    # 2. Add to output processor (local)
    self.output_processor.add_request(request, ...)
    
    # 3. Send to EngineCore (separate process via ZMQ)
    await self.engine_core.add_request_async(request)
```

**Data Flow:**
- `EngineCoreRequest` → `EngineCoreClient` → ZMQ socket → `EngineCore` process

---

## Step 4: EngineCore and Scheduler

### File: `/packages/vllm/vllm/v1/engine/core.py`

**Class:** `EngineCore` (Lines 78-218)

**Function:** `add_request()` (Lines 282-313)

```python
def add_request(self, request: Request, request_wave: int = 0):
    # Validate and add to scheduler
    self.scheduler.add_request(request)
```

**Function:** `step()` (Lines 349-375)

```python
def step(self) -> tuple[dict[int, EngineCoreOutputs], bool]:
    # 1. Schedule batch
    scheduler_output = self.scheduler.schedule()
    
    # 2. Execute model
    future = self.model_executor.execute_model(scheduler_output, non_block=True)
    
    # 3. Get grammar output (for structured decoding)
    grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
    
    # 4. Wait for model result and sample tokens
    model_output = future.result()
    if model_output is None:
        model_output = self.model_executor.sample_tokens(grammar_output)
    
    # 5. Update scheduler with outputs
    engine_core_outputs = self.scheduler.update_from_output(
        scheduler_output, model_output
    )
    return engine_core_outputs, model_executed
```

**SchedulerOutput Contains:**
- `scheduled_new_reqs: list[NewRequestData]`
- `scheduled_cached_reqs: ScheduledCachedReqs`
- `num_scheduled_tokens: dict[str, int]`
- `total_num_scheduled_tokens: int`
- `finished_req_ids: set[str]`

---

## Step 5: TPU Worker

### File (vLLM): `/packages/vllm/vllm/v1/worker/tpu_worker.py`

This file conditionally loads the TPU worker:

```python
if USE_TPU_INFERENCE:
    from tpu_inference.worker.tpu_worker import TPUWorker as TpuInferenceWorker
    TPUWorker = TpuInferenceWorker
```

### File (tpu-inference): `/packages/tpu-inference/tpu_inference/worker/tpu_worker.py`

**Class:** `TPUWorker` (Lines 61-472)

**Function:** `execute_model()` (Lines 297-338)

```python
def execute_model(
    self,
    scheduler_output: SchedulerOutput,
) -> Optional[ModelRunnerOutput]:
    # Handle pipeline parallelism (receive intermediate tensors if not first rank)
    if self.rank == 0:
        intermediate_tensors = None
    else:
        # Receive from previous PP rank
        intermediate_tensors = get_pp_group().recv_tensor_dict(...)
    
    # Execute model runner
    output = self.model_runner.execute_model(scheduler_output, intermediate_tensors)
    
    # Send intermediate tensors if not last rank
    if isinstance(output, JaxIntermediateTensors):
        get_pp_group().send_tensor_dict(...)
        return None
    
    return output if self.is_driver_worker else None
```

**Function:** `sample_tokens()` (Lines 340-342)

```python
def sample_tokens(self, grammar_output: GrammarOutput) -> ModelRunnerOutput:
    return self.model_runner.sample_tokens(grammar_output)
```

---

## Step 6: TPU Model Runner - Forward Pass

### File: `/packages/tpu-inference/tpu_inference/runner/tpu_runner.py`

**Class:** `TPUModelRunner` (Lines 247-2000+)

**Function:** `execute_model()` (Lines 602-614)

```python
@time_function
def execute_model(
    self,
    scheduler_output: "VllmSchedulerOutput",
    intermediate_tensors: Optional[JaxIntermediateTensors] = None,
) -> ModelRunnerOutput | JaxIntermediateTensors | None:
    _, output = self._execute_model(scheduler_output, intermediate_tensors)
    return output
```

**Function:** `_execute_model()` (Lines 765-893)

```python
def _execute_model(
    self,
    scheduler_output: "VllmSchedulerOutput",
    intermediate_tensors: Optional[JaxIntermediateTensors] = None,
) -> tuple[AttentionMetadata, JaxIntermediateTensors | ModelRunnerOutput | None]:
    
    # 1. Update persistent batch state
    self.persistent_batch_manager.update_states(scheduler_output, ...)
    
    # 2. Prepare inputs (input_ids, positions, attention metadata)
    (input_ids, input_positions, attn_metadata, _, logits_indices,
     spec_decode_metadata, logits_indices_selector, padded_num_reqs
    ) = self._prepare_inputs(scheduler_output)
    
    # 3. Handle multimodal inputs (if applicable)
    if self.is_multimodal_model:
        self.mm_manager.execute_mm_encoder(scheduler_output)
        mm_embeds = self.mm_manager.gather_mm_embeddings(...)
    
    # 4. Get embeddings
    input_ids, inputs_embeds = self._get_input_ids_embeds(input_ids, mm_embeds)
    
    # 5. Execute model forward pass (JAX JIT compiled)
    with set_forward_context(None, self.vllm_config):
        (self.kv_caches, hidden_states, aux_hidden_states) = self.model_fn(
            self.state,           # Model weights
            self.kv_caches,       # KV cache
            input_ids,            # Token IDs
            attn_metadata,        # Attention metadata
            inputs_embeds,        # Input embeddings (for MM)
            input_positions,      # Position IDs
            tuple(self.layer_name_to_kvcache_index.items()),
            lora_metadata,
            intermediate_tensors,
            self.is_first_rank,
            self.is_last_rank,
        )
    
    # 6. Select hidden states and compute logits
    hidden_states = self._select_from_array_fn(hidden_states, logits_indices)
    logits = self.compute_logits_fn(self.state, hidden_states, lora_metadata)
    
    # 7. Store state for sample_tokens()
    self.execute_model_state = ExecuteModelState(
        scheduler_output=scheduler_output,
        attn_metadata=attn_metadata,
        input_ids=input_ids,
        hidden_states=hidden_states,
        logits=logits,
        ...
    )
    return attn_metadata, None
```

**Data Structures:**
- `AttentionMetadata`:
  - `input_positions: jax.Array`
  - `block_tables: jax.Array` 
  - `seq_lens: jax.Array`
  - `query_start_loc: jax.Array`
  - `request_distribution: list[int]`

---

## Step 7: Sampling

### File: `/packages/tpu-inference/tpu_inference/runner/tpu_runner.py`

**Function:** `sample_tokens()` (Lines 616-675)

```python
def sample_tokens(
    self,
    grammar_output: "GrammarOutput | None",
) -> ModelRunnerOutput | AsyncTPUModelRunnerOutput:
    # Retrieve cached state from execute_model
    scheduler_output = self.execute_model_state.scheduler_output
    logits = self.execute_model_state.logits
    ...
    self.execute_model_state = None
    
    # Apply structured decoding if needed
    if grammar_output is not None:
        logits = self.structured_decoding_manager.structured_decode_fn(
            require_struct_decoding, grammar_bitmask_padded, logits, arange
        )
    
    return self._sample_from_logits(...)
```

**Function:** `_sample_from_logits()` (Lines 895-1134)

```python
def _sample_from_logits(
    self,
    scheduler_output, attn_metadata, input_ids, hidden_states,
    logits, aux_hidden_states, spec_decode_metadata, kv_connector_output,
    logits_indices_selector, padded_num_reqs, full_hidden_states,
) -> ModelRunnerOutput | AsyncTPUModelRunnerOutput:
    
    # 1. Create sampling metadata
    tpu_sampling_metadata = TPUSupportedSamplingMetadata.from_input_batch(
        self.mesh, self.input_batch, padded_num_reqs, sharding=sharding
    )
    
    # 2. Get RNG key for sampling
    if tpu_sampling_metadata.do_sampling:
        self.rng_params_for_sampling, step_rng = jax.random.split(
            self.rng_params_for_sampling
        )
    
    # 3. Sample tokens (from tpu_inference/layers/jax/sample/sampling.py)
    next_tokens = sample(
        step_rng,
        self.mesh,
        logits,
        tpu_sampling_metadata,
    )
    
    # 4. Compute logprobs if requested
    if tpu_sampling_metadata.logprobs:
        logprobs = self._compute_and_gather_logprobs(
            logits, next_tokens, self.model_config.max_logprobs
        )
    
    # 5. Update request states with sampled tokens
    for req_idx, req_state, _ in request_seq_lens:
        sampled_ids = valid_sampled_token_ids[req_idx]
        self.input_batch.token_ids_cpu[req_idx, start_idx:end_idx] = sampled_ids
        req_state.output_token_ids.extend(sampled_ids)
    
    # 6. Build and return output
    return ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index=self.input_batch.req_id_to_index,
        sampled_token_ids=valid_sampled_token_ids,
        logprobs=logprobs_lists,
        prompt_logprobs_dict=prompt_logprobs_dict,
        pooler_output=[],
        kv_connector_output=kv_connector_output,
    )
```

**ModelRunnerOutput Contains:**
- `req_ids: list[str]`
- `req_id_to_index: dict[str, int]`
- `sampled_token_ids: list[list[int]]`
- `logprobs: LogprobsLists | None`
- `prompt_logprobs_dict: dict[str, LogprobsTensors | None]`

---

## Step 8: Output Processing

### File: `/packages/vllm/vllm/v1/engine/output_processor.py`

**Class:** `OutputProcessor`

The output handler loop in `AsyncLLM._run_output_handler()` (Lines 475-543):

```python
async def output_handler():
    while True:
        # 1. Pull EngineCoreOutputs from EngineCore
        outputs = await engine_core.get_output_async()
        
        # 2. Process outputs
        processed_outputs = output_processor.process_outputs(
            outputs.outputs, outputs.timestamp, iteration_stats
        )
        
        # 3. Push to request queues (RequestOutputCollector)
        # RequestOutputs are pushed to their queues internally
```

---

## Step 9: Response Generation

### File: `/packages/vllm/vllm/entrypoints/openai/serving_completion.py`

**Function:** `request_output_to_completion_response()` (Lines 517-630)

```python
def request_output_to_completion_response(
    self,
    final_res_batch: list[RequestOutput],
    request: CompletionRequest,
    request_id: str,
    created_time: int,
    model_name: str,
    tokenizer: TokenizerLike | None,
    request_metadata: RequestResponseMetadata,
) -> CompletionResponse:
    
    choices: list[CompletionResponseChoice] = []
    for final_res in final_res_batch:
        for output in final_res.outputs:
            choice_data = CompletionResponseChoice(
                index=len(choices),
                text=output_text,
                logprobs=logprobs,
                finish_reason=output.finish_reason,
                ...
            )
            choices.append(choice_data)
    
    return CompletionResponse(
        id=request_id,
        created=created_time,
        model=model_name,
        choices=choices,
        usage=usage,
    )
```

---

## Key Data Structures Summary

### Request Flow Data

| Stage | Data Structure | Key Fields |
|-------|---------------|------------|
| API Input | `CompletionRequest` | prompt, max_tokens, temperature, top_p |
| Engine Request | `EngineCoreRequest` | request_id, prompt_token_ids, sampling_params |
| Scheduler Output | `SchedulerOutput` | scheduled_new_reqs, num_scheduled_tokens, block_tables |
| Model Input | `AttentionMetadata` | input_positions, block_tables, seq_lens |
| Model Output | `ModelRunnerOutput` | req_ids, sampled_token_ids, logprobs |
| Engine Output | `EngineCoreOutput` | request_id, new_token_ids, finish_reason |
| API Response | `CompletionResponse` | id, choices, usage |

### TPU-Specific Components

| Component | File | Purpose |
|-----------|------|---------|
| TPUWorker | `tpu_inference/worker/tpu_worker.py` | Worker process for TPU |
| TPUModelRunner | `tpu_inference/runner/tpu_runner.py` | Model execution on TPU |
| KVCacheManager | `tpu_inference/runner/kv_cache_manager.py` | KV cache allocation |
| CompilationManager | `tpu_inference/runner/compilation_manager.py` | JAX JIT compilation |
| PersistentBatchManager | `tpu_inference/runner/persistent_batch_manager.py` | Batch state management |

---

## Execution Flow Sequence

```
1. HTTP POST /v1/completions
   └─> FastAPI router (api_server.py:529)

2. create_completion()
   └─> OpenAIServingCompletion.create_completion() (serving_completion.py:84)
       ├─> Tokenize prompt
       ├─> Create SamplingParams
       └─> Call engine_client.generate()

3. AsyncLLM.generate() (async_llm.py:360)
   ├─> add_request() → InputProcessor.process_inputs()
   ├─> Send to EngineCore via ZMQ
   └─> Yield from RequestOutputCollector queue

4. EngineCore.step() (core.py:349)
   ├─> scheduler.schedule() → SchedulerOutput
   ├─> model_executor.execute_model()
   └─> scheduler.update_from_output()

5. TPUWorker.execute_model() (tpu_worker.py:297)
   └─> model_runner.execute_model()

6. TPUModelRunner._execute_model() (tpu_runner.py:765)
   ├─> _prepare_inputs() → input_ids, positions, attn_metadata
   ├─> model_fn() → hidden_states (JAX JIT compiled forward)
   ├─> _select_from_array_fn() → sample positions
   └─> compute_logits_fn() → logits

7. TPUModelRunner.sample_tokens() (tpu_runner.py:616)
   ├─> Apply structured decoding (if needed)
   └─> _sample_from_logits() → ModelRunnerOutput

8. sample() (sampling.py)
   └─> JAX sampling: argmax (greedy) or categorical (random)

9. EngineCore sends EngineCoreOutputs via ZMQ
   └─> AsyncLLM.output_handler() processes outputs

10. OutputProcessor.process_outputs()
    └─> Push RequestOutput to per-request queue

11. OpenAIServingCompletion receives RequestOutput
    └─> request_output_to_completion_response() → CompletionResponse

12. HTTP Response (JSON or SSE stream)
```

---

## File Reference Summary

### vLLM Package (`/packages/vllm/vllm/`)

| File | Purpose |
|------|---------|
| `entrypoints/openai/api_server.py` | FastAPI routes, middleware |
| `entrypoints/openai/serving_completion.py` | Completion API handler |
| `entrypoints/openai/serving_engine.py` | Base serving class |
| `engine/protocol.py` | EngineClient interface |
| `v1/engine/async_llm.py` | Async LLM engine client |
| `v1/engine/core.py` | EngineCore main loop |
| `v1/engine/__init__.py` | EngineCoreRequest, EngineCoreOutput |
| `v1/worker/tpu_worker.py` | TPU worker (loads tpu_inference) |
| `v1/worker/tpu_model_runner.py` | vLLM's TPU model runner (PyTorch/XLA) |

### TPU-Inference Package (`/packages/tpu-inference/tpu_inference/`)

| File | Purpose |
|------|---------|
| `worker/tpu_worker.py` | TPU worker implementation |
| `runner/tpu_runner.py` | TPU model runner (JAX) |
| `runner/kv_cache_manager.py` | KV cache management |
| `runner/compilation_manager.py` | JAX JIT compilation |
| `runner/input_batch.py` | Input batch state |
| `runner/persistent_batch_manager.py` | Batch state updates |
| `layers/jax/sample/sampling.py` | JAX sampling functions |
| `models/common/model_loader.py` | Model loading |

---

## Appendix A: Streaming Response Path

This section details the differences when `stream=true` is set in the completion request, enabling Server-Sent Events (SSE) streaming.

### Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          Streaming vs Non-Streaming                         │
├─────────────────────────────────────────────────────────────────────────────┤
│ Non-Streaming:                                                              │
│   generate() → collect all outputs → CompletionResponse → JSONResponse     │
│                                                                             │
│ Streaming (SSE):                                                            │
│   generate() → yield each token → CompletionStreamResponse → SSE chunks    │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

### Step A1: API Layer - Stream Decision

### File: `/packages/vllm/vllm/entrypoints/openai/serving_completion.py`

**Function:** `create_completion()` (Lines 258-273)

```python
# Determine streaming mode
stream = request.stream and not request.use_beam_search

# Streaming response
if stream:
    return self.completion_stream_generator(
        request, engine_prompts, result_generator,
        request_id, created_time, model_name, ...
    )

# Non-streaming response
final_res_batch: list[RequestOutput | None] = [None] * num_prompts
async for i, res in result_generator:
    final_res_batch[i] = res
return self.request_output_to_completion_response(final_res_batch, ...)
```

---

### Step A2: Streaming Generator

### File: `/packages/vllm/vllm/entrypoints/openai/serving_completion.py`

**Function:** `completion_stream_generator()` (Lines 326-515)

This async generator yields SSE-formatted chunks for each token:

```python
async def completion_stream_generator(
    self,
    request: CompletionRequest,
    engine_prompts: list[TokensPrompt | EmbedsPrompt],
    result_generator: AsyncIterator[tuple[int, RequestOutput]],
    request_id: str,
    created_time: int,
    model_name: str,
    num_prompts: int,
    tokenizer: TokenizerLike | None,
    request_metadata: RequestResponseMetadata,
) -> AsyncGenerator[str, None]:
    
    # Track state across iterations
    previous_text_lens = [0] * num_choices * num_prompts
    previous_num_tokens = [0] * num_choices * num_prompts
    
    try:
        # Iterate over each output from the engine
        async for prompt_idx, res in result_generator:
            for output in res.outputs:
                # Calculate delta (new text since last chunk)
                delta_text = output.text
                delta_token_ids = output.token_ids
                
                # Build streaming chunk
                chunk = CompletionStreamResponse(
                    id=request_id,
                    created=created_time,
                    model=model_name,
                    choices=[
                        CompletionResponseStreamChoice(
                            index=i,
                            text=delta_text,
                            logprobs=logprobs,
                            finish_reason=finish_reason,
                            stop_reason=stop_reason,
                        )
                    ],
                )
                
                # Yield SSE-formatted response
                response_json = chunk.model_dump_json(exclude_unset=False)
                yield f"data: {response_json}\n\n"
        
        # Final usage chunk (if requested)
        if include_usage:
            final_usage_chunk = CompletionStreamResponse(
                id=request_id, created=created_time, model=model_name,
                choices=[], usage=final_usage_info,
            )
            yield f"data: {final_usage_chunk.model_dump_json()}\n\n"
            
    except Exception as e:
        data = self.create_streaming_error_response(e)
        yield f"data: {data}\n\n"
    
    # SSE termination signal
    yield "data: [DONE]\n\n"
```

---

### Step A3: Engine Generate - Async Streaming

### File: `/packages/vllm/vllm/v1/engine/async_llm.py`

**Function:** `generate()` (Lines 360-460)

The engine's generate function is an async generator that yields `RequestOutput` objects as they become available:

```python
async def generate(
    self,
    prompt: EngineCoreRequest | PromptType,
    sampling_params: SamplingParams,
    request_id: str,
    ...
) -> AsyncGenerator[RequestOutput, None]:
    """
    Main function called by the API server to kick off a request:
      1) Making an AsyncStream (RequestOutputCollector) for the Request.
      2) Processing the Input.
      3) Adding the Request to the OutputProcessor.
      4) Adding the Request to the EngineCore (separate process).
    
    A separate output_handler loop runs in a background AsyncIO task,
    pulling outputs from EngineCore and putting them into the
    per-request RequestOutputCollector.
    """
    
    # Start background output handler (if not already running)
    self._run_output_handler()
    
    # Add request and get queue for receiving outputs
    q = await self.add_request(
        request_id, prompt, sampling_params, ...
    )
    
    # Yield outputs as they arrive (streaming)
    finished = False
    while not finished:
        # Non-blocking get if available, else await
        out = q.get_nowait() or await q.get()
        finished = out.finished
        yield out  # <-- Each yield is a streaming chunk
```

---

### Step A4: RequestOutputCollector - Per-Request Queue

### File: `/packages/vllm/vllm/v1/engine/output_processor.py`

**Class:** `RequestOutputCollector` (Lines 35-84)

This is the per-request queue that connects the background output handler to the generate() async generator:

```python
class RequestOutputCollector:
    """
    Collects streamed RequestOutputs per individual request,
    for hand-off to the consuming asyncio generate task.
    
    When streaming deltas, RequestOutputs are merged if the
    producer gets ahead of the consumer.
    """
    
    def __init__(self, output_kind: RequestOutputKind, request_id: str):
        self.aggregate = output_kind == RequestOutputKind.DELTA
        self.request_id = request_id
        self.output: RequestOutput | Exception | None = None
        self.ready = asyncio.Event()
    
    def put(self, output: RequestOutput | Exception) -> None:
        """Non-blocking put operation (called by output_handler)."""
        if self.output is None or isinstance(output, Exception):
            self.output = output
            self.ready.set()
        elif isinstance(self.output, RequestOutput):
            # Merge outputs if producer is ahead of consumer
            self.output.add(output, aggregate=self.aggregate)
    
    async def get(self) -> RequestOutput:
        """Blocking get operation (called by generate())."""
        while (output := self.output) is None:
            await self.ready.wait()
        self.output = None
        self.ready.clear()
        if isinstance(output, Exception):
            raise output
        return output
    
    def get_nowait(self) -> RequestOutput | None:
        """Non-blocking get for performance optimization."""
        output = self.output
        if output is not None:
            self.output = None
            self.ready.clear()
        return output
```

---

### Step A5: Background Output Handler

### File: `/packages/vllm/vllm/v1/engine/async_llm.py`

**Function:** `_run_output_handler()` (Lines 475-544)

This background asyncio task continuously pulls outputs from EngineCore and distributes them to per-request queues:

```python
def _run_output_handler(self):
    """Background loop: pulls from EngineCore and pushes to AsyncStreams."""
    
    async def output_handler():
        while True:
            # 1) Pull EngineCoreOutputs from the EngineCore (via ZMQ)
            outputs = await engine_core.get_output_async()
            
            # 2) Process outputs and push to per-request queues
            processed_outputs = output_processor.process_outputs(
                outputs.outputs, outputs.timestamp, iteration_stats
            )
            # NOTE: RequestOutputs are pushed to their queues internally
            # by the output_processor, not returned here
            
            # 3) Abort any requests that finished due to stop strings
            await engine_core.abort_requests_async(
                processed_outputs.reqs_to_abort
            )
    
    self.output_handler = asyncio.create_task(output_handler())
```

---

### Step A6: API Server - StreamingResponse

### File: `/packages/vllm/vllm/entrypoints/openai/api_server.py`

**Function:** `create_completion()` (Lines 550-560)

```python
@router.post("/v1/completions", ...)
async def create_completion(request: CompletionRequest, raw_request: Request):
    handler = completion(raw_request)
    generator = await handler.create_completion(request, raw_request)
    
    if isinstance(generator, ErrorResponse):
        return JSONResponse(content=generator.model_dump(), ...)
    elif isinstance(generator, CompletionResponse):
        return JSONResponse(content=generator.model_dump(), ...)
    
    # Streaming: wrap async generator in FastAPI StreamingResponse
    return StreamingResponse(content=generator, media_type="text/event-stream")
```

---

### Streaming Response Format (SSE)

Each streamed chunk follows the Server-Sent Events format:

```
data: {"id":"cmpl-123","object":"text_completion","created":1234567890,"model":"llama-2-7b","choices":[{"index":0,"text":" Hello","logprobs":null,"finish_reason":null}]}

data: {"id":"cmpl-123","object":"text_completion","created":1234567890,"model":"llama-2-7b","choices":[{"index":0,"text":" world","logprobs":null,"finish_reason":null}]}

data: {"id":"cmpl-123","object":"text_completion","created":1234567890,"model":"llama-2-7b","choices":[{"index":0,"text":"!","logprobs":null,"finish_reason":"stop"}]}

data: {"id":"cmpl-123","object":"text_completion","created":1234567890,"model":"llama-2-7b","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":3,"total_tokens":13}}

data: [DONE]
```

---

### Streaming Execution Flow

```
1. HTTP POST /v1/completions (stream=true)
   └─> FastAPI router (api_server.py:529)

2. create_completion() returns AsyncGenerator
   └─> OpenAIServingCompletion.completion_stream_generator()

3. FastAPI wraps in StreamingResponse
   └─> StreamingResponse(content=generator, media_type="text/event-stream")

4. AsyncLLM.generate() is async generator
   ├─> add_request() → creates RequestOutputCollector queue
   ├─> Sends to EngineCore via ZMQ
   └─> Yields from RequestOutputCollector as outputs arrive

5. Background output_handler() task
   ├─> Pulls EngineCoreOutputs from EngineCore (ZMQ)
   ├─> OutputProcessor.process_outputs()
   └─> Pushes RequestOutput to per-request queue

6. Each token generation cycle in EngineCore:
   ├─> TPUModelRunner._execute_model() → forward pass
   ├─> TPUModelRunner.sample_tokens() → sample next token
   ├─> Scheduler.update_from_output() → EngineCoreOutput
   └─> Sends via ZMQ to AsyncLLM

7. completion_stream_generator() receives RequestOutput
   ├─> Builds CompletionStreamResponse
   ├─> Serializes to JSON
   └─> Yields SSE chunk: "data: {...}\n\n"

8. StreamingResponse sends chunks to client
   └─> HTTP chunked transfer encoding

9. Final chunks:
   ├─> Usage info (if requested)
   └─> "data: [DONE]\n\n"
```

---

### Key Differences: Streaming vs Non-Streaming

| Aspect | Non-Streaming | Streaming |
|--------|---------------|-----------|
| Response Type | `JSONResponse` | `StreamingResponse` |
| Content Type | `application/json` | `text/event-stream` |
| Data Format | Single JSON object | Multiple SSE chunks |
| Token Delivery | All at once | One-by-one as generated |
| Memory Usage | Accumulates full response | Streams incrementally |
| Latency | Wait for completion | First token latency |
| Client Code | `response.json()` | `EventSource` or line-by-line |


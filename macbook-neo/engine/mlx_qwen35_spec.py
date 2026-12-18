"""
Exact O(1)-rewindable GatedDeltaNet checkpointing + Prefix-Cache Segment Checkpointing
+ Tuned Auto-Bypass Adaptive Speculative Decoding for Qwen3.5 hybrid models on Apple Silicon MLX.
"""
from __future__ import annotations
import copy
import sys
import mlx.core as mx
import mlx.nn as nn
import mlx_lm.generate
from mlx_lm.models import cache as cache_mod, gated_delta as gd_mod, qwen3_5 as q35_mod

MAX_SPEC_T = 10
_INSTALLED = False

def _make_gated_delta_kernel_ckpt():
    if not mx.metal.is_available():
        return None
    source = """
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;
        auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
        y += b_idx * T * Hv * Dv + hv_idx * Dv;
        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;
        auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk;
        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          state[i] = static_cast<float>(i_state[s_idx]);
        }
        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;
        for (int t = 0; t < T; ++t) {
          float kv_mem = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] * g_[hv_idx];
            kv_mem += state[i] * k_[s_idx];
          }
          kv_mem = simd_sum(kv_mem);
          auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];
          float out = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] + k_[s_idx] * delta;
            out += state[i] * q_[s_idx];
          }
          out = simd_sum(out);
          if (thread_index_in_simdgroup == 0) {
            y[dv_idx] = static_cast<InT>(out);
          }
          auto o_st_t = state_all + (((b_idx * T + t) * Hv + hv_idx) * Dv + dv_idx) * Dk;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            o_st_t[s_idx] = static_cast<StT>(state[i]);
          }
          q_ += Hk * Dk; k_ += Hk * Dk; v_ += Hv * Dv; y += Hv * Dv; g_ += Hv; beta_ += Hv;
        }
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          o_state[s_idx] = static_cast<StT>(state[i]);
        }
    """
    return mx.fast.metal_kernel(
        name="gated_delta_step_ckpt",
        input_names=["q", "k", "v", "g", "beta", "state_in", "T"],
        output_names=["y", "state_out", "state_all"],
        source=source,
    )

_ckpt_kernel = _make_gated_delta_kernel_ckpt()

def _gated_delta_ckpt(q, k, v, g, beta, state):
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[2], v.shape[3]
    return _ckpt_kernel(
        inputs=[q, k, v, g, beta, state, T],
        template=[("InT", q.dtype), ("StT", state.dtype), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
        grid=(32, Dv, B * Hv), threadgroup=(32, 4, 1),
        output_shapes=[(B, T, Hv, Dv), state.shape, (B, T, Hv, Dv, Dk)],
        output_dtypes=[q.dtype, state.dtype, state.dtype],
    )

def _strip_spec_temp(cache_list):
    """Clear transient rewind checkpoints so LRUPromptCache never pins extra tensors in RAM."""
    if not cache_list:
        return
    for c in cache_list:
        if isinstance(c, cache_mod.ArraysCache):
            if hasattr(c, "_batch_ckpt"):
                c._batch_ckpt = None
            if hasattr(c, "_hist"):
                c._hist = None

def _ac_spec_trim(self, n: int) -> int:
    if n <= 0:
        if hasattr(self, "_batch_ckpt"):
            self._batch_ckpt = None
        return 0
    bc = getattr(self, "_batch_ckpt", None)
    if bc is not None:
        conv_input, state_all, S, n_keep = bc
        t = S - 1 - n
        if t < 0:
            raise ValueError(f"ArraysCache batch cannot spec_trim {n} from S={S}")
        self.cache[0] = mx.contiguous(conv_input[:, t + 1 : t + 1 + n_keep, :])
        self.cache[1] = mx.contiguous(state_all[:, t, :, :, :])
        self._batch_ckpt = None
        self._hist = [(self.cache[0], self.cache[1])]
        return n
    hist = getattr(self, "_hist", None)
    if not hist or len(hist) <= n:
        raise ValueError(f"ArraysCache cannot spec_trim {n} (have {len(hist) if hist else 0})")
    del hist[-n:]
    self.cache[0], self.cache[1] = hist[-1]
    return n

def _spec_trim_cache(cache_list, num_tokens: int):
    for c in cache_list:
        if isinstance(c, cache_mod.ArraysCache):
            c.spec_trim(num_tokens)
        elif num_tokens > 0 and c.is_trimmable():
            c.trim(num_tokens)

def _prefill_segment(model, cache_slice, tokens_list, step_size: int):
    """Prefill a full segment (all tokens) into cache_slice in step_size chunks."""
    if not tokens_list:
        return
    arr = mx.array(tokens_list, mx.uint32)
    idx = 0
    total = arr.size
    while idx < total:
        end = min(idx + step_size, total)
        model(arr[idx:end][None], cache=cache_slice)
        mx.eval([ci.state for ci in cache_slice])
        idx = end
        mx.clear_cache()

def _install_serve_single_checkpointing():
    """Patch mlx_lm.server.ResponseGenerator._serve_single to checkpoint prompt segments
    (system prompt / context) for BOTH target and draft models so non-trimmable ArraysCache
    models keep warm ~0.5s prefix-cache hits during speculative decoding."""
    import mlx_lm.server as S

    def _serve_single_with_segments(self, request, stream):
        rqueue, request, args = request

        def progress(tokens_processed, tokens_total):
            rqueue.put((tokens_processed, tokens_total))

        try:
            model = self.model_provider.model
            tokenizer = self.model_provider.tokenizer
            draft_model = self.model_provider.draft_model

            prompt, segments, segment_types, initial_state, vision = self._tokenize(
                tokenizer, request, args
            )
            stop_sequences, text_sm = self._make_state_machine(
                self.model_provider.model_key,
                tokenizer,
                args.stop_words,
            )

            ctx = S.GenerationContext(
                has_thinking=tokenizer.has_thinking,
                has_tool_calling=tokenizer.has_tool_calling,
                tool_parser=tokenizer.tool_parser,
                text_sm=text_sm,
                initial_state=initial_state,
                prompt=prompt,
            )
            rqueue.put(ctx)

            if args.seed is not None:
                mx.random.seed(args.seed)

            sampler = S._make_sampler(args, tokenizer)
            logits_processors = S._make_logits_processors(args)

            self._log_cache_stats()
            cache_key = vision.cache_key if vision is not None else prompt[:]
            cache, rest = self.prompt_cache.fetch_nearest_cache(
                self.model_provider.model_key, cache_key
            )
            ctx.prompt_cache_count = len(prompt) - len(rest)
            rest = prompt[ctx.prompt_cache_count :]

            # Guard: stream_generate requires at least 1 uncached token
            if cache is not None and len(rest) == 0:
                cache = None
                ctx.prompt_cache_count = 0
                rest = prompt[:]

            if cache is None:
                cache = S.make_prompt_cache(model)
                if draft_model is not None:
                    cache += S.make_prompt_cache(draft_model)

            # Segment-boundary prefix checkpointing for text requests (matches batched path)
            if vision is None and len(rest) > 1 and segments:
                rem_segs = [list(s) for s in segments]
                rem_types = list(segment_types)
                N = ctx.prompt_cache_count
                while N > 0 and rem_segs:
                    if N >= len(rem_segs[0]):
                        N -= len(rem_segs.pop(0))
                        rem_types.pop(0)
                    else:
                        rem_segs[0] = rem_segs[0][N:]
                        break

                n_model_layers = len(model.layers)
                model_cache = cache[:n_model_layers]
                draft_cache = cache[n_model_layers:] if draft_model is not None else None
                step_size = max(int(self.cli_args.prefill_step_size or 512), 64)
                prefix_len = ctx.prompt_cache_count
                total_rest = len(rest)
                processed = 0

                if len(rem_segs) > 1:
                    with mx.stream(stream):
                        for seg, seg_type in zip(rem_segs[:-1], rem_types[:-1]):
                            if not seg:
                                continue
                            _prefill_segment(model, model_cache, seg, step_size)
                            if draft_model is not None and draft_cache is not None:
                                _prefill_segment(draft_model, draft_cache, seg, step_size)
                            prefix_len += len(seg)
                            processed += len(seg)
                            progress(processed, total_rest)
                            _strip_spec_temp(cache)
                            self.prompt_cache.insert_cache(
                                self.model_provider.model_key,
                                prompt[:prefix_len],
                                copy.deepcopy(cache),
                                cache_type=seg_type,
                            )
                    rest = rem_segs[-1]
                elif len(rem_segs) == 1 and len(rem_segs[0]) >= 128:
                    # Long single-segment prompt: checkpoint all but last 1 token so exact repeats are warm
                    seg_prefix = rem_segs[0][:-1]
                    with mx.stream(stream):
                        _prefill_segment(model, model_cache, seg_prefix, step_size)
                        if draft_model is not None and draft_cache is not None:
                            _prefill_segment(draft_model, draft_cache, seg_prefix, step_size)
                    prefix_len += len(seg_prefix)
                    progress(len(seg_prefix), total_rest)
                    _strip_spec_temp(cache)
                    self.prompt_cache.insert_cache(
                        self.model_provider.model_key,
                        prompt[:prefix_len],
                        copy.deepcopy(cache),
                        cache_type="user",
                    )
                    rest = [rem_segs[0][-1]]

            input_embeddings = None
            if vision is not None:
                n = sum(i < ctx.prompt_cache_count for i in vision.starts)
                if pixel_values := vision.pixel_values[n:]:
                    input_embeddings = model.embed_inputs(
                        mx.array(rest), pixel_values=pixel_values
                    )
                    mx.eval(input_embeddings)

            stop_matcher = stop_sequences.matcher()
            for gen in S.stream_generate(
                model=model,
                stream=stream,
                tokenizer=tokenizer,
                prompt=rest,
                max_tokens=args.max_tokens,
                sampler=sampler,
                logits_processors=logits_processors,
                prompt_cache=cache,
                draft_model=draft_model,
                num_draft_tokens=args.num_draft_tokens,
                input_embeddings=input_embeddings,
                prompt_progress_callback=progress,
                prefill_step_size=self.cli_args.prefill_step_size,
                kv_bits=self.cli_args.kv_bits,
                kv_group_size=self.cli_args.kv_group_size,
                quantized_kv_start=self.cli_args.quantized_kv_start,
            ):
                finish_reason = gen.finish_reason

                if stop_matcher.advance(gen.token):
                    finish_reason = "stop"

                rqueue.put(
                    S.Response(
                        gen.text,
                        gen.token,
                        gen.logprobs[gen.token].item(),
                        finish_reason,
                        S._format_top_logprobs(
                            gen.logprobs, args.top_logprobs, tokenizer
                        ),
                    )
                )
                cache_key.append(gen.token)

                if ctx._should_stop:
                    if self._is_distributed:
                        raise NotImplementedError()
                    break

                if finish_reason is not None:
                    break

            rqueue.put(None)

            _strip_spec_temp(cache)
            self.prompt_cache.insert_cache(
                self.model_provider.model_key, cache_key, cache
            )
            mx.clear_cache()

        except Exception as e:
            rqueue.put(e)

    S.ResponseGenerator._serve_single = _serve_single_with_segments

def install():
    global _INSTALLED
    if _INSTALLED or _ckpt_kernel is None:
        return
    _INSTALLED = True
    cache_mod.ArraysCache.spec_trim = _ac_spec_trim
    _orig_gdn_call = q35_mod.GatedDeltaNet.__call__

    def _patched_gdn_call(self, inputs, mask=None, cache=None):
        B, S, _ = inputs.shape
        if cache is None or mask is not None or B != 1 or cache.lengths is not None or S > MAX_SPEC_T:
            out = _orig_gdn_call(self, inputs, mask=mask, cache=cache)
            if cache is not None and B == 1:
                cache._batch_ckpt = None
                cache._hist = [(cache[0], cache[1])]
            return out
        if self.sharding_group is not None:
            inputs = q35_mod.sum_gradients(self.sharding_group)(inputs)
        qkv = self.in_proj_qkv(inputs)
        z = self.in_proj_z(inputs).reshape(B, S, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(inputs)
        a = self.in_proj_a(inputs)
        conv_state = cache[0] if cache[0] is not None else mx.zeros((B, self.conv_kernel_size - 1, self.conv_dim), dtype=inputs.dtype)
        conv_input = mx.concatenate([conv_state, qkv], axis=1)
        n_keep = self.conv_kernel_size - 1
        cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
        conv_out = nn.silu(self.conv1d(conv_input))
        q, k, v = [t.reshape(B, S, h, d) for t, h, d in zip(
            mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
            [self.num_k_heads, self.num_k_heads, self.num_v_heads],
            [self.head_k_dim, self.head_k_dim, self.head_v_dim],
        )]
        state = cache[1] if cache[1] is not None else mx.zeros((B, self.num_v_heads, self.head_v_dim, self.head_k_dim), dtype=mx.float32)
        q, k = gd_mod.normalize_qk(q, k, inv_scale=self.head_k_dim**-0.5, eps=1e-6)
        if S == 1:
            out, new_state = gd_mod.gated_delta_update(q, k, v, a, b, self.A_log, self.dt_bias, state=state, mask=None, use_kernel=True)
            cache[1] = new_state
            cache._batch_ckpt = None
            hist = getattr(cache, "_hist", None)
            if hist is None:
                hist = []
                cache._hist = hist
            hist.append((cache[0], new_state))
            if len(hist) > MAX_SPEC_T:
                del hist[:-MAX_SPEC_T]
        else:
            g = gd_mod.compute_g(self.A_log, a, self.dt_bias)
            beta = mx.sigmoid(b)
            out, new_state, state_all = _gated_delta_ckpt(q, k, v, g, beta, state)
            cache[1] = new_state
            cache._batch_ckpt = (conv_input, state_all, S, n_keep)
            cache._hist = [(cache[0], new_state)]
        out = self.norm(out, z)
        return self.out_proj(out.reshape(B, S, -1))

    q35_mod.GatedDeltaNet.__call__ = _patched_gdn_call
    gen_mod = sys.modules["mlx_lm.generate"]

    def adaptive_speculative_generate_step(
        prompt, model, draft_model, stream=gen_mod.generation_stream, *,
        num_draft_tokens=5, max_tokens=256, sampler=None, logits_processors=None,
        prompt_cache=None, prefill_step_size=512, kv_bits=None, kv_group_size=64,
        quantized_kv_start=5000,
    ):
        y = prompt.astype(mx.uint32)
        prev_tokens = None
        if prompt_cache is None:
            model_cache = cache_mod.make_prompt_cache(model)
            draft_cache = cache_mod.make_prompt_cache(draft_model)
        else:
            model_cache = prompt_cache[: len(model.layers)]
            draft_cache = prompt_cache[len(model.layers) :]
        sampler = sampler or gen_mod.greedy_sampler
        is_greedy = sampler is gen_mod.greedy_sampler

        def _draft_step(y_in):
            logits = draft_model(y_in[None], cache=draft_cache)
            return mx.argmax(logits[:, -1, :], axis=-1).astype(mx.uint32)

        def _target_step(y_in, n_predict):
            logits = model(y_in[None], cache=model_cache)
            logits = logits[:, -n_predict:, :]
            if logits_processors:
                nonlocal prev_tokens
                out_y, out_lp = [], []
                yy = y_in[: -(n_predict - 1)] if n_predict > 1 else y_in
                for i in range(n_predict):
                    prev_tokens = mx.concatenate([prev_tokens, yy]) if prev_tokens is not None else yy
                    li = logits[:, i, :]
                    for proc in logits_processors:
                        li = proc(prev_tokens, li)
                    lp = li - mx.logsumexp(li, axis=-1, keepdims=True)
                    yy = sampler(lp)
                    out_y.append(yy); out_lp.append(lp)
                return mx.concatenate(out_y, axis=0), mx.concatenate(out_lp, axis=0)
            sq = logits.squeeze(0)
            if is_greedy:
                return mx.argmax(sq, axis=-1).astype(mx.uint32), sq
            lp = sq - mx.logsumexp(sq, axis=-1, keepdims=True)
            return sampler(lp), lp

        def _prefill(m, c, yy):
            while yy.size > 1:
                n_to_process = min(prefill_step_size, yy.size - 1)
                m(yy[:n_to_process][None], cache=c)
                mx.eval([ci.state for ci in c])
                yy = yy[n_to_process:]
                mx.clear_cache()
            return yy

        with mx.stream(stream):
            draft_y = _prefill(draft_model, draft_cache, y)
            y = _prefill(model, model_cache, y)
            cur_k = min(max(int(num_draft_tokens), 0), 5)
            bypass_left = 0
            bypass_backoff = 8
            low_streak = 0
            draft_queue = draft_y.tolist()
            ntoks = 0
            num_draft = 0
            n = 0
            needs_rewind = False
            try:
                while max_tokens < 0 or ntoks < max_tokens:
                    rem = (max_tokens - ntoks) if max_tokens > 0 else cur_k
                    if cur_k == 0 or bypass_left > 0 or rem <= 1:
                        num_draft = 0
                        tokens, logprobs = _target_step(y, 1)
                        mx.eval(tokens)
                        t0 = int(tokens[0].item())
                        ntoks += 1
                        yield t0, logprobs[0], False
                        if max_tokens > 0 and ntoks >= max_tokens: break
                        y = mx.array([t0], mx.uint32)
                        draft_queue.append(t0)
                        if bypass_left > 0: bypass_left -= 1
                        continue
                    num_draft = min(rem - 1, cur_k)
                    if num_draft <= 0: num_draft = 1
                    dy = mx.array(draft_queue, mx.uint32)
                    ys = []
                    for _ in range(num_draft):
                        dy = _draft_step(dy)
                        mx.async_eval(dy)
                        ys.append(dy)
                    draft_tokens = mx.concatenate(ys)
                    y_cat = mx.concatenate([y, draft_tokens])
                    tokens, logprobs = _target_step(y_cat, num_draft + 1)
                    needs_rewind = True
                    mx.eval(tokens, draft_tokens)
                    draft_tokens_list = draft_tokens.tolist()
                    tokens_list = tokens.tolist()
                    n = 0
                    while n < num_draft:
                        if tokens_list[n] != draft_tokens_list[n]: break
                        n += 1; ntoks += 1
                        yield tokens_list[n - 1], logprobs[n - 1], True
                        if max_tokens > 0 and ntoks >= max_tokens: break
                    if max_tokens < 0 or ntoks < max_tokens:
                        ntoks += 1
                        yield tokens_list[n], logprobs[n], False
                    if max_tokens > 0 and ntoks >= max_tokens: break
                    _spec_trim_cache(model_cache, num_draft - n)
                    _spec_trim_cache(draft_cache, max(num_draft - n - 1, 0))
                    needs_rewind = False
                    y = mx.array([tokens_list[n]], mx.uint32)
                    if n == num_draft:
                        draft_queue = [draft_tokens_list[-1], tokens_list[n]]
                    else:
                        draft_queue = [tokens_list[n]]
                    if n == num_draft:
                        cur_k = min(cur_k + 1, 5)
                        low_streak = 0
                        bypass_backoff = 8
                    elif n >= 2:
                        low_streak = 0
                        bypass_backoff = 8
                    else:
                        low_streak += 2 if n == 0 else 1
                        cur_k = max(cur_k - 1, 2)
                        if low_streak >= 2:
                            bypass_left = bypass_backoff
                            bypass_backoff = min(bypass_backoff * 2, 24)
                            low_streak = 0
                            cur_k = 2
            finally:
                if needs_rewind and num_draft > 0:
                    _spec_trim_cache(model_cache, num_draft - n)
                    _spec_trim_cache(draft_cache, max(num_draft - n - 1, 0))
                else:
                    _spec_trim_cache(model_cache, 0)
                    _spec_trim_cache(draft_cache, 0)
                _strip_spec_temp(model_cache)
                _strip_spec_temp(draft_cache)

    gen_mod.speculative_generate_step = adaptive_speculative_generate_step
    _install_serve_single_checkpointing()


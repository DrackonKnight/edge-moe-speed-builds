"""Thin wrapper around mlx_lm.server: removes per-token logprob host-sync, enables exact O(1)-rewindable
Qwen3.5 speculative decoding when --draft-model is passed, caps MLX Metal buffer cache for 8 GB Macs,
and persists Layer A slot cache asynchronously on CPU stream."""
import hashlib, json, os, pathlib, sys, threading
import mlx.core as mx
import mlx.utils
import mlx_lm.server as S
from mlx_lm.models.cache import LRUPromptCache as _LRU, save_prompt_cache as _save_pc, load_prompt_cache as _load_pc

# Cap MLX Metal allocator buffer pool on 8 GB Mac so macOS never enters swap/compressor thrash!
mx.set_cache_limit(128 * 1024 * 1024)

if "--draft-model" in sys.argv:
    import mlx_qwen35_spec
    mlx_qwen35_spec.install()

class _LP:
    def __getitem__(self, _k): return self
    def item(self): return 0.0

class _G:
    __slots__ = ("_g",)
    def __init__(self, g): self._g = g
    logprobs = _LP()
    def __getattr__(self, name): return getattr(self._g, name)

_orig = S.stream_generate
def _fast_stream(*a, **k):
    try:
        for g in _orig(*a, **k):
            yield _G(g)
    finally:
        mx.clear_cache()
S.stream_generate = _fast_stream

if os.environ.get("MLX_FAST_SINGLE") == "1":
    S.ResponseGenerator._is_batchable = lambda self, args: False

_bnext = S.BatchGenerator.next
def _fast_next(self):
    p, g = _bnext(self)
    for r in g: r.logprobs = _LP()
    return p, g
S.BatchGenerator.next = _fast_next

_SLOT_DIR = pathlib.Path.home() / "neo_agent_home" / "slot_cache"
_SLOT_MAX_ENTRIES = 2
_SLOT_MAX_BYTES = 256 * 1024 * 1024
_slot_lock = threading.Lock()
_slot_restored = [False]
_slot_saving = [False]

def _slot_model_id():
    argv = sys.argv
    m = argv[argv.index("--model") + 1] if "--model" in argv else "unknown"
    if "--draft-model" in argv:
        d = argv[argv.index("--draft-model") + 1]
        return f"{m}::draft={d}"
    return m

def _slot_persist(tokens, prompt_cache, cache_type):
    try:
        _SLOT_DIR.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha1(json.dumps(list(tokens)).encode()).hexdigest()[:16]
        live = _SLOT_DIR / ("entry_%s.safetensors" % key)
        tmp = _SLOT_DIR / ("entry_%s.tmp.safetensors" % key)
        tmp.unlink(missing_ok=True)
        with mx.stream(mx.cpu):
            _save_pc(str(tmp), prompt_cache, metadata={"model": _slot_model_id(), "cache_type": cache_type})
        tmp.replace(live)
        meta = {"model": _slot_model_id(), "cache_type": cache_type, "tokens": list(tokens)}
        (_SLOT_DIR / ("entry_%s.meta.json" % key)).write_text(json.dumps(meta))
        entries = sorted(_SLOT_DIR.glob("entry_*.safetensors"), key=lambda p: p.stat().st_mtime)
        total = sum(p.stat().st_size for p in entries)
        while len(entries) > _SLOT_MAX_ENTRIES or total > _SLOT_MAX_BYTES:
            old = entries.pop(0)
            total -= old.stat().st_size
            old.unlink(missing_ok=True)
            old.with_suffix(".meta.json").unlink(missing_ok=True)
    except Exception as e:
        print("slot persist failed:", e, flush=True)

def _slot_persist_async(tokens, prompt_cache, cache_type):
    # Evaluate arrays on caller (GPU) thread first, then write to disk on background CPU stream
    try:
        mx.eval([c.state for c in prompt_cache])
    except Exception:
        pass
    def _worker():
        with _slot_lock:
            _slot_persist(tokens, prompt_cache, cache_type)
    threading.Thread(target=_worker, daemon=True).start()

def _slot_restore(cache_obj, model):
    if _slot_restored[0]: return
    _slot_restored[0] = True
    try:
        if not _SLOT_DIR.exists(): return
        for meta_path in sorted(_SLOT_DIR.glob("entry_*.meta.json")):
            live = meta_path.with_suffix("").with_suffix(".safetensors")
            try: meta = json.loads(meta_path.read_text())
            except Exception: continue
            if meta.get("model") != _slot_model_id() or not live.exists(): continue
            prompt_cache = _load_pc(str(live))
            _slot_saving[0] = True
            try: _orig_insert(cache_obj, model, meta["tokens"], prompt_cache, cache_type=meta.get("cache_type", "assistant"))
            finally: _slot_saving[0] = False
            print("slot restored:", meta_path.name, len(meta["tokens"]), "tokens", flush=True)
    except Exception as e:
        print("slot restore failed:", e, flush=True)

_orig_insert = _LRU.insert_cache
def _insert_with_persist(self, model, tokens, prompt_cache, *, cache_type="assistant"):
    _orig_insert(self, model, tokens, prompt_cache, cache_type=cache_type)
    if not _slot_saving[0] and cache_type == "system" and len(tokens) >= 256:
        key = hashlib.sha1(json.dumps(list(tokens)).encode()).hexdigest()[:16]
        if not (_SLOT_DIR / ("entry_%s.safetensors" % key)).exists():
            _slot_persist_async(list(tokens), prompt_cache, cache_type)
_LRU.insert_cache = _insert_with_persist

_orig_fetch = _LRU.fetch_nearest_cache
def _fetch_with_restore(self, model, tokens):
    with _slot_lock: _slot_restore(self, model)
    return _orig_fetch(self, model, tokens)
_LRU.fetch_nearest_cache = _fetch_with_restore

if __name__ == "__main__":
    sys.exit(S.main())
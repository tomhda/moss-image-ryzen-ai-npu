"""Keep the 42 FFN sessions while cycling through bounded sets of attention layers."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import time

import dit_runtime as dd


def reuse_plan(size, available_mb):
    """Budget separately for retained FFNs and the current attention group."""
    if size == 512 and available_mb < 10600:
        return None  # The normal 21-layer worker fits in less RAM.
    return (4, 11000) if size == 1024 else (7, 10600)


def free_memory():
    free = dd.mem_snapshot().get('avail_mb') or 0
    if free < 2560:
        raise RuntimeError(f'Less than 2.5 GiB available during FFN reuse ({free:.0f} MiB)')
    return free


class ReusedFFN:
    """All loads finish before inference. Drop only attention between groups."""
    def __init__(self, opts):
        from ort_dd import Runtime
        if not 1 <= opts.load_threads <= 4:
            raise ValueError('load_threads must be between 1 and 4')
        self.opts = opts
        self.sessions = {}
        self.layers = list(dd.session_parts(range(42), opts.size))
        self.threads = opts.load_threads
        self.stats = dict(ffn_sessions=0, attention_sessions=0, create_s=0., release_s=0.,
                          min_free_mb=free_memory())
        start = time.perf_counter()
        self.runtime = Runtime(dd.custom_op())
        # session_parts interleaves A,T. Initialize pair 0 on this thread.
        # Keep at least one DD session alive while replacing attention.
        self._add(self.layers[:2], serial=True)
        self._add(self.layers[3::2])
        self.stats['create_s'] += time.perf_counter() - start

    def _open(self, part):
        i, kind, folder, model = part
        session = self.runtime.open(folder, model, self.opts)
        if kind == 'A' and self.opts.verify_attention:
            session = dd.CheckedAttention(session, i)
        return f'{i}:{kind}', session

    def sample(self):
        self.stats['min_free_mb'] = min(self.stats['min_free_mb'], free_memory())

    def _add(self, parts, serial=False):
        if serial or self.threads == 1:
            for part in parts:
                key, session = self._open(part)
                self.sessions[key] = session
                self.sample()
        else:
            with ThreadPoolExecutor(max_workers=self.threads) as pool:
                for i in range(0, len(parts), self.threads):
                    self.sessions.update(pool.map(self._open, parts[i:i + self.threads]))
                    self.sample()
        for _, kind, _, _ in parts:
            self.stats['ffn_sessions' if kind == 'T' else 'attention_sessions'] += 1

    @contextmanager
    def group(self, layers):
        start = time.perf_counter()
        self.sample()
        self._add([self.layers[2*i] for i in layers if f'{i}:A' not in self.sessions])
        self.stats['create_s'] += time.perf_counter() - start
        try:
            yield self.sessions
        finally:
            start = time.perf_counter()
            for i in layers:
                del self.sessions[f'{i}:A']
            self.stats['release_s'] += time.perf_counter() - start

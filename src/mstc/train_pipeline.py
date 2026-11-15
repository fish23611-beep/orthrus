"""One-batch causal candidate lookahead, after the previous forward commits.

Only immutable input rows and exact candidates are prepared off thread.
The worker never runs an encoder, optimizer, or random operation. At most one
uncommitted native catalogue transaction exists; it is consumed by the next
forward or rolled back when the context exits. No representations are cached.
"""
from concurrent.futures import ThreadPoolExecutor

_END = object()


class CandidatePrefetcher:
    def __init__(self, model, batches, k):
        self.sampler = model.candidate_sampler
        self.batches = iter(batches)
        self.k = k
        self.had_instance_method = 'prepare_batch' in self.sampler.__dict__
        self.original = self.sampler.prepare_batch
        self.future = None
        self.ready = None
        self.ready_batch = None
        self.pool = None
        self.expected_commit_key = None

    def __enter__(self):
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='mstc-candidates')
        self.sampler.prepare_batch = self._consume
        return self

    def __iter__(self):
        return self

    def __next__(self):
        if self.ready is not None:
            raise RuntimeError('previous candidates were not consumed')
        if self.future is None:
            return next(self.batches)
        future, self.future = self.future, None
        value = future.result()
        if value is _END:
            raise StopIteration
        self.ready_batch, self.ready = value
        return self.ready_batch

    def _consume(self, batch, k, observer=None):
        if self.ready is None:
            ready = self.original(batch, k, observer=observer)
            self.expected_commit_key = ready[1].last_key
            return ready
        if batch is not self.ready_batch or k != self.k or observer is not None:
            raise RuntimeError('lookahead batch identity or candidate contract changed')
        ready, self.ready = self.ready, None
        self.ready_batch = None
        self.expected_commit_key = ready[1].last_key
        return ready

    def _next_and_prepare(self):
        try:
            batch = next(self.batches)
        except StopIteration:
            return _END
        return batch, self.original(batch, self.k)

    def prefetch_after_forward(self):
        """Call only after model.forward has committed its true batch."""
        if self.expected_commit_key is None or self.sampler.last_key != self.expected_commit_key:
            raise RuntimeError('current forward must commit before candidate lookahead')
        if self.future is not None or self.ready is not None:
            raise RuntimeError('only one causal candidate lookahead is allowed')
        self.future = self.pool.submit(self._next_and_prepare)
        self.expected_commit_key = None

    def __exit__(self, *exc):
        try:
            if self.future is not None:
                # Wait before rollback: never leave a worker mutating the mirror.
                try:
                    self.future.result()
                except BaseException:
                    if exc[0] is None:
                        raise
        finally:
            self.pool.shutdown(wait=True)
            if self.had_instance_method:
                self.sampler.prepare_batch = self.original
            else:
                del self.sampler.prepare_batch
            self.sampler.abort_prepared()
            self.future = self.ready = self.ready_batch = None

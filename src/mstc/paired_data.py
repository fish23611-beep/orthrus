"""P5-19 full-window, read-only source. TEST discovery is explicit and deferred."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import torch
from torch_geometric.data import TemporalData

from .rcd_realdata import NormalWindowSource
from runtime.runtime_profiler import get_profiler

TEST_FILES = {'THEIA_E3': ['graph_10', 'graph_12', 'graph_13'],
              'THEIA_E5': ['graph_14', 'graph_15']}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


class PairedWindowSource(NormalWindowSource):
    def __init__(self, dataset, root=None, *, max_events=None, max_windows=None):
        super().__init__(dataset, root)
        manifest = json.loads(self.manifest_path.read_text())
        if manifest.get('test_files') != TEST_FILES[dataset]:
            raise ValueError('TEST split contract mismatch (manifest only)')
        self.max_events = max_events  # CPU dry-run only; never a formal budget.
        self.max_windows = max_windows
        self.test_opened = False
        self.raw_cache = OrderedDict()
        self._test_maps = {}
        self._node_universes = {}
        self._cap_headers()
        self.validate_sequence()

    def validate_sequence(self):
        previous = None
        for h in self.active:
            raw = self._raw(h["path"])
            first, last = int(raw.t[0]), int(raw.t[h["selected_events"]-1])
            if last < first or (previous is not None and first < previous):
                raise ValueError("nonchronological TRAIN/VAL/TEST boundary")
            previous = last

    def _cap_headers(self):
        left = {}
        self.active = []
        for h in self.headers:
            if self.max_windows is not None and h['index'] >= self.max_windows:
                continue
            n = h['events']
            if self.max_events is not None:
                left.setdefault(h['split'], self.max_events)
                n = min(n, left[h['split']]); left[h['split']] -= n
            if n:
                self.active.append(dict(h, selected_events=n))

    def inventory(self, batch_size=512):
        return {s: dict(events=sum(h['events'] for h in self.headers if h['split'] == s),
                        windows=len(self.paths[s]),
                        nonempty_windows=sum(h['events'] > 0 for h in self.headers if h['split'] == s),
                        batches=sum((h['events'] + batch_size - 1)//batch_size for h in self.headers if h['split'] == s),
                        bytes=sum(p.stat().st_size for p in self.paths[s]))
                for s in self.paths}

    def identity(self):
        # No TEST file discovery, labels, or event tensors here.
        return dict(dataset=self.dataset, cache=str(self.cache.resolve()), provenance=self.provenance,
                    manifest_sha256=sha256(self.manifest_path), statistics_sha256=sha256(self.statistics_path),
                    files=[dict(h, bytes=Path(h['path']).stat().st_size,
                                mtime_ns=Path(h['path']).stat().st_mtime_ns) for h in self.headers],
                    dry_run_max_events=self.max_events,
                    **({'dry_run_max_windows': self.max_windows} if self.max_windows is not None else {}))

    def open_test(self, frozen):
        if not frozen or frozen.get('stage') != 'FROZEN_EVALUATION' or not frozen.get('profiles'):
            raise ValueError('TEST requires frozen checkpoints, calibrators and thresholds')
        if frozen['source_identity'] != self.identity():
            raise ValueError('data changed after freeze')
        if self.test_opened:
            return
        self.paths['test'] = sorted(p for p in (self.cache/'test').iterdir() if p.is_file())
        offset = sum(h['events'] for h in self.headers)
        for i, path in enumerate(self.paths['test']):
            raw = self._test_maps[str(path)] = self._open(path)
            n = raw.src.numel()
            self.headers.append(dict(path=str(path), split='test', index=i, events=n, global_offset=offset))
            offset += n
        self.test_opened = True
        self._cap_headers()
        self.validate_sequence()

    def _raw(self, path):
        value = self._test_maps.get(path)
        if value is not None:
            return value
        value = self.raw_cache.pop(path, None)
        if value is None:
            with get_profiler().timer('training.window_deserialize', detail=True):
                value = self._open(path)
        self.raw_cache[path] = value
        while len(self.raw_cache) > 16:
            self.raw_cache.popitem(last=False)
        return value

    def rows(self, header, indices, cfg, *, raw=None):
        if raw is None:
            raw = self._raw(header['path'])
        data = TemporalData(**{k: getattr(raw, k)[indices].clone() for k in ('src', 'dst', 't', 'msg')})
        if data.src.dtype != torch.long or data.dst.dtype != torch.long:
            raise ValueError('node identity must be int64')
        if (data.src < 0).any() or (data.dst < 0).any():
            raise ValueError('negative node identity')
        local = torch.arange(indices.start, indices.stop) if isinstance(indices, slice) else indices
        data.global_event_index = local.clone() + header['global_offset']
        return self.adapt(data, cfg, owned_rows=True)

    def batches(self, split, cfg, *, profile=False, rows_per_chunk=None, read_window=None):
        if split == 'test' and not self.test_opened:
            raise ValueError('TEST is not frozen')
        previous = None
        size = rows_per_chunk or cfg.detection.gnn_training.encoder.batch_size
        profiler = get_profiler()
        read_window = read_window or self._raw
        for h in self.active:
            if h['split'] != split:
                continue
            # Hold the current input while historical lookups rotate the mmap LRU.
            window_started = perf_counter() if profile else 0.
            raw = read_window(h['path'])
            window_load = perf_counter() - window_started if profile else 0.
            for left in range(0, h['selected_events'], size):
                started = perf_counter() if profile else 0.
                stop = min(left + size, h['selected_events'])
                with profiler.timer('training.batch_rows', detail=True):
                    b = self.rows(h, slice(left, stop), cfg, raw=raw)
                if (b.t[1:] < b.t[:-1]).any() or (previous is not None and int(b.t[0]) < previous):
                    raise ValueError('nonchronological split/window sequence')
                previous = int(b.t[-1])
                if profile:
                    b.source_window = h['index']
                    b.source_window_started = window_started
                    b.source_window_load_seconds = window_load if left == 0 else 0.
                    b.source_window_last = stop == h['selected_events']
                    b.input_read_parse_seconds = perf_counter() - started
                yield b

    def training_batches(self, cfg, *, profile=False, device=None):
        if device is None or device.type != 'cuda' or os.environ.get('MSTC_NTA_PREFETCH') != '1':
            yield from self.batches('train', cfg, profile=profile)
            return
        # The worker owns its mmap LRU and reads immutable source rows only.
        # Sampling and graph history remain on the training thread.
        reader = copy(self)
        reader.raw_cache = OrderedDict()
        stream = reader.batches('train', cfg, profile=profile)
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix='nta-input') as pool:
            pending = pool.submit(next, stream, None)
            while (batch := pending.result()) is not None:
                pending = pool.submit(next, stream, None)
                yield batch

    def nodes(self):
        for split in self.paths:
            if split in self._node_universes:
                continue
            # Dense membership only, with no scoring access to future incidence.
            # Preserve sparse original IDs and sorted numeric order.
            observed = torch.empty(0, dtype=torch.bool)
            for h in self.active:
                if h['split'] != split:
                    continue
                raw = self._raw(h['path'])
                n = h['selected_events']
                endpoints = (raw.src[:n], raw.dst[:n])
                width = max(int(a.max()) for a in endpoints) + 1
                if width > observed.numel():
                    grown = torch.zeros(max(width, 2 * observed.numel()), dtype=torch.bool)
                    grown[:observed.numel()] = observed
                    observed = grown
                for endpoint in endpoints:
                    observed[endpoint] = True
            self._node_universes[split] = observed.nonzero().flatten()
        return torch.unique(torch.cat(list(self._node_universes.values())), sorted=True)

    def order_hash(self, split='train'):
        payload = [(h['path'], h['global_offset'], h['selected_events']) for h in self.active if h['split'] == split]
        return hashlib.sha256(json.dumps(payload).encode()).hexdigest()


class MappedHistory:
    """Sparse event lookup: mmap a bounded set of windows; materialize selected rows only."""
    mapped_window_limit = 256
    mapped_byte_limit = 6 * 1024**3
    row_byte_limit = 32 * 1024**2

    def __init__(self, source, cfg, *, nta_inference=False):
        self.source, self.cfg = source, cfg
        self.compact_history_projection = nta_inference or hasattr(cfg, 'nta')
        for name in ('src', 'dst', 't', 'msg', 'edge_type', 'x_src', 'x_dst'):
            setattr(self, name, True)  # capability markers consumed by encoder
        self.headers = sorted(source.active, key=lambda h: h['global_offset'])
        self.starts = torch.tensor([h['global_offset'] for h in self.headers], dtype=torch.long)
        # Static source rows only: no graph state, sampling result or encoded
        # representation is cached. Four bounded requests cover consecutive
        # src/dst/t/features lookups without reparsing each event five times.
        self._row_cache = OrderedDict()
        self._row_cache_bytes = 0

        # Keep read-only mmap handles across requests. The OS can evict clean
        # pages independently of this cache's mapped-file and byte limits.
        self._columnar = (self.compact_history_projection and type(source) is PairedWindowSource
                          and cfg.dataset_view.mode == 'host_network_full')
        self._mapped_windows = OrderedDict()
        self._mapped_bytes = 0

    def runtime_identity(self):
        return dict(columnar=self._columnar,
                    mmap_windows=self.mapped_window_limit if self._columnar else 16,
                    mmap_bytes=self.mapped_byte_limit if self._columnar else None,
                    query_cache_bytes=self.row_byte_limit)

    def get_event_values(self, field, event_ids):
        return self.get_event_columns((field,), event_ids)[0]

    def get_event_columns(self, fields, event_ids):
        ids = event_ids.detach().cpu().contiguous()
        key = (ids.dtype, tuple(ids.shape), ids.numpy().tobytes())
        cached = self._row_cache.pop(key, None)
        if cached is not None:
            self._row_cache[key] = cached
            groups = cached[0]
        else:
            groups = self._select_columns(ids) if self._columnar else self._select_rows(ids)
            size = sum(v.numel()*v.element_size() for _, data, inverse in groups
                       for v in [inverse, *[v for _, v in data.items() if isinstance(v, torch.Tensor)]])
            size += len(key[2]) + sum(p.numel() * p.element_size() for p, _, _ in groups if p is not None)
            if size <= self.row_byte_limit:
                while self._row_cache and (len(self._row_cache) >= 4 or self._row_cache_bytes+size > self.row_byte_limit):
                    _, (_, old_size) = self._row_cache.popitem(last=False)
                    self._row_cache_bytes -= old_size
                self._row_cache[key] = (groups, size)
                self._row_cache_bytes += size
        if self._columnar:
            _, data, inverse = groups[0]
            return tuple(getattr(data, field).index_select(0, inverse) for field in fields)
        if not groups:
            raise ValueError('empty historical lookup')
        columns = []
        for field in fields:
            sample = getattr(groups[0][1], field)
            column = torch.empty((ids.numel(), *sample.shape[1:]), dtype=sample.dtype)
            for positions, data, inverse in groups:
                column[positions] = getattr(data, field)[inverse]
            columns.append(column)
        return tuple(columns)

    def _window(self, path):
        entry = self._mapped_windows.pop(path, None)
        if entry is None:
            raw = self.source._raw(path)
            size = Path(path).stat().st_size
            if size > self.mapped_byte_limit:
                return raw
            while self._mapped_windows and (
                len(self._mapped_windows) >= self.mapped_window_limit
                or self._mapped_bytes + size > self.mapped_byte_limit
            ):
                _, (_, evicted_size) = self._mapped_windows.popitem(last=False)
                self._mapped_bytes -= evicted_size
            entry = raw, size
            self._mapped_bytes += size
        self._mapped_windows[path] = entry
        return entry[0]

    def _select_columns(self, ids):
        unique, inverse = torch.unique(ids, sorted=True, return_inverse=True)
        if not unique.numel():
            raise ValueError('empty historical lookup')
        windows = torch.searchsorted(self.starts, unique, right=True) - 1
        if windows[0] < 0:
            raise ValueError('unavailable historical event')
        indices, counts = torch.unique_consecutive(windows, return_counts=True)
        columns = {field: [] for field in ('src', 'dst', 't', 'msg')}
        offset = 0
        for index, count in zip(indices.tolist(), counts.tolist()):
            header = self.headers[index]
            local = unique[offset:offset + count] - header['global_offset']
            if local[-1] >= header['selected_events']:
                raise ValueError('historical event outside selected source')
            raw = self._window(header['path'])
            for field, parts in columns.items():
                parts.append(getattr(raw, field).index_select(0, local))
            offset += count
        data = TemporalData(**{field: parts[0] if len(parts) == 1 else torch.cat(parts)
                               for field, parts in columns.items()},
                            global_event_index=unique)
        if data.src.dtype != torch.long or data.dst.dtype != torch.long:
            raise ValueError('node identity must be int64')
        if (data.src < 0).any() or (data.dst < 0).any():
            raise ValueError('negative node identity')
        return [(None, self.source.adapt(data, self.cfg, owned_rows=True), inverse)]

    def _select_rows(self, ids):
        wi = torch.searchsorted(self.starts, ids, right=True)-1
        if (wi < 0).any():
            raise ValueError('unavailable historical event')
        groups = []
        for index in wi.unique().tolist():
            positions = (wi == index).nonzero().flatten()
            h = self.headers[index]; local = ids[positions]-h['global_offset']
            if (local >= h['selected_events']).any():
                raise ValueError('historical event outside selected source')
            unique, inverse = torch.unique(local, sorted=True, return_inverse=True)
            data = self.source.rows(h, unique, self.cfg)
            groups.append((positions, data, inverse))
        return groups


class ScoringHistory(MappedHistory):
    """Static history for one scoring pass with fixed model weights."""

    def __init__(self, training_history):
        super().__init__(training_history.source, training_history.cfg, nta_inference=True)
        # Keep only read-only mmap handles. Unlike parsed rows, the clean pages
        # behind these handles remain reclaimable by the OS.
        self._scoring_windows = {path: raw for path, (raw, _) in training_history._mapped_windows.items()}
        self._projections = {}
        self.projection_calls = 0
        self.projection_rows = 0
        self.window_opens = 0

    def _window(self, path):
        raw = self._scoring_windows.get(path)
        if raw is None:
            raw = self.source._raw(path)
            self._scoring_windows[path] = raw
            self.window_opens += 1
        return raw

    def project_history(self, layer, target, features, event_ids, writes):
        cache = self._projections.setdefault(layer, OrderedDict())
        indices, outputs = [], []
        ids = event_ids.tolist()
        for row, node in writes:
            event = ids[row]
            value = cache.get(event)
            if value is None:
                # Preserve the original single-row FP32 linear operation.
                value = layer(features[row])
                cache[event] = value
                self.projection_calls += 1
                if len(cache) > 32768:
                    cache.popitem(last=False)
            indices.append(node)
            outputs.append(value)
        self.projection_rows += len(indices)
        if indices:
            target.index_copy_(0, torch.tensor(indices, device=target.device), torch.stack(outputs))


def scoring_history(full):
    return ScoringHistory(full) if isinstance(full, MappedHistory) else full

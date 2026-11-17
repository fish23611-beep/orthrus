"""P5-19 full-window, read-only source. TEST discovery is explicit and deferred."""
from collections import OrderedDict
import hashlib
import json
import os
from time import perf_counter
from pathlib import Path

import torch
from torch_geometric.data import TemporalData

from .rcd_realdata import NormalWindowSource

TEST_FILES = {'THEIA_E3': ['graph_10', 'graph_12', 'graph_13'],
              'THEIA_E5': ['graph_14', 'graph_15']}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


class PairedWindowSource(NormalWindowSource):
    def __init__(self, dataset, root=None, *, max_events=None):
        super().__init__(dataset, root)
        manifest = json.loads(self.manifest_path.read_text())
        if manifest.get('test_files') != TEST_FILES[dataset]:
            raise ValueError('TEST split contract mismatch (manifest only)')
        self.max_events = max_events  # CPU dry-run only; never a formal budget.
        self.test_opened = False
        self.raw_cache = OrderedDict()
        # Keep one read-only mmap descriptor per declared TRAIN/VAL window.
        # Tensor payloads stay file backed; rows() always returns owned clones.
        # A four-window LRU thrashes when one scale spans many older windows.
        # open_test() explicitly extends the same finite source manifest.
        self.raw_cache_limit = max(4, len(self.headers))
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
                    dry_run_max_events=self.max_events)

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
            raw = self._open(path); n = raw.src.numel()
            self.headers.append(dict(path=str(path), split='test', index=i, events=n, global_offset=offset))
            offset += n
        self.raw_cache_limit = max(4, len(self.headers))
        self.test_opened = True
        self._cap_headers()
        self.validate_sequence()

    def _raw(self, path):
        value = self.raw_cache.pop(path, None)
        if value is None:
            value = self._open(path)
        self.raw_cache[path] = value
        while len(self.raw_cache) > self.raw_cache_limit:
            self.raw_cache.popitem(last=False)
        return value

    def rows(self, header, indices, cfg):
        raw = self._raw(header['path'])
        data = TemporalData(**{k: getattr(raw, k)[indices].clone() for k in ('src', 'dst', 't', 'msg')})
        if data.src.dtype != torch.long or data.dst.dtype != torch.long:
            raise ValueError('node identity must be int64')
        if (data.src < 0).any() or (data.dst < 0).any():
            raise ValueError('negative node identity')
        local = torch.arange(indices.start, indices.stop) if isinstance(indices, slice) else indices
        data.global_event_index = local.clone() + header['global_offset']
        return self.adapt(data, cfg)

    def batches(self, split, cfg):
        if split == 'test' and not self.test_opened:
            raise ValueError('TEST is not frozen')
        previous = None
        size = cfg.detection.gnn_training.encoder.batch_size
        for h in self.active:
            if h['split'] != split:
                continue
            for left in range(0, h['selected_events'], size):
                b = self.rows(h, slice(left, min(left+size, h['selected_events'])), cfg)
                if (b.t[1:] < b.t[:-1]).any() or (previous is not None and int(b.t[0]) < previous):
                    raise ValueError('nonchronological split/window sequence')
                previous = int(b.t[-1])
                b.edge_index = torch.stack((b.src, b.dst))
                yield b

    def nodes(self):
        # Exact sorted universe, with a bounded bitmap for ordinary numeric IDs.
        # The old repeated union sorts the growing universe once per window.
        upper = -1
        lower = 0
        for h in self.active:
            raw = self._raw(h['path']); n = h['selected_events']
            for values in (raw.src[:n], raw.dst[:n]):
                if values.numel():
                    upper = max(upper, int(values.max()))
                    lower = min(lower, int(values.min()))
        if lower >= 0 and upper < 64*1024**2:
            seen = torch.zeros(upper+1, dtype=torch.bool)
            for h in self.active:
                raw = self._raw(h['path']); n = h['selected_events']
                seen[raw.src[:n]] = True
                seen[raw.dst[:n]] = True
            return seen.nonzero().flatten()
        # Sparse/invalid-ID inputs retain the original behavior and bounds.
        ids = torch.empty(0, dtype=torch.long)
        for h in self.active:
            raw = self._raw(h['path']); n = h['selected_events']
            ids = torch.unique(torch.cat((ids, raw.src[:n], raw.dst[:n])), sorted=True)
        return ids

    def order_hash(self, split='train'):
        payload = [(h['path'], h['global_offset'], h['selected_events']) for h in self.active if h['split'] == split]
        return hashlib.sha256(json.dumps(payload).encode()).hexdigest()


class MappedHistory:
    """Sparse event lookup: mmap up to four windows; materialize selected rows only."""
    def __init__(self, source, cfg):
        self.source, self.cfg = source, cfg
        for name in ('src', 'dst', 't', 'msg', 'edge_type', 'x_src', 'x_dst'):
            setattr(self, name, True)  # capability markers consumed by encoder
        self.headers = sorted(source.active, key=lambda h: h['global_offset'])
        self.starts = torch.tensor([h['global_offset'] for h in self.headers], dtype=torch.long)
        # Static source rows only: no graph state, sampling result or encoded
        # representation is cached. Four bounded requests cover consecutive
        # src/dst/t/features lookups without reparsing each event five times.
        self._row_cache = OrderedDict()
        self._row_cache_bytes = 0
        self._row_cache_limit = 32 * 1024 * 1024
        self._dense = None
        self.dense_receipt = dict(enabled=False, bytes=0, build_seconds=0.)
        setting = os.environ.get('MSTC_HISTORY_DENSE', '0')
        if setting not in ('0','1'):
            raise ValueError('MSTC_HISTORY_DENSE must be 0 or 1')
        if setting == '1' and cfg.dataset_view.mode == 'host_network_full':
            self._build_dense_raw()

    @staticmethod
    def _dense_digest(values):
        """Content checksum for private static cache, bounded temporary memory."""
        digest = hashlib.sha256()
        for name, value in sorted(values.items()):
            digest.update(str((name, str(value.dtype), tuple(value.shape))).encode())
            for part in value.split(8192):
                digest.update(memoryview(part.contiguous().numpy()))
        return digest.hexdigest()

    def _build_dense_raw(self):
        """Compact raw TRAIN/VAL rows once, retaining original adaptation on reads.

        No candidate/graph visibility is derived from this storage. The caller
        supplies the same already-filtered historical IDs; unavailable rows
        remain invalid. No model tensor, gradient or parameter is retained.
        """
        mark = perf_counter()
        from .experiment_utils import stable_config_hash
        parsed = os.environ.get('MSTC_HISTORY_DENSE_PARSE','0')
        if parsed not in ('0','1'):raise ValueError('MSTC_HISTORY_DENSE_PARSE must be 0 or 1')
        storage_key = '_dense_history_parsed' if parsed == '1' else '_dense_history_raw'
        config_sha = stable_config_hash(self.cfg)
        # A source may acquire TEST headers after a normal-only cache was
        # built. Bind this private in-memory cache to the exact static source
        # manifest, selected ranges and file versions, not config alone.
        identity = dict(schema='test-static-history-v2', config_sha256=config_sha,
                        parsed=parsed, source=self.source.identity(), headers=self.headers)
        source_sha = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        cap = int(os.environ.get('MSTC_HISTORY_DENSE_MAX_BYTES', str(24*1024**3)))
        cached = getattr(self.source, storage_key, None)
        if cached is not None and cached[1].get('source_identity_sha256') == source_sha:
            if cached[1]['bytes'] <= cap:
                if self._dense_digest(cached[0]) != cached[1]['content_sha256']:
                    raise ValueError('static dense history cache integrity mismatch')
                self._dense, self.dense_receipt = cached
            else:self.dense_receipt.update(reason='capacity fallback',required_bytes=cached[1]['bytes'])
            return
        if not self.headers:return
        first = self.source._raw(self.headers[0]['path'])
        if first.msg.ndim != 2:
            self.dense_receipt.update(reason='malformed source fallback');return
        width = first.msg.shape[1]
        count = max(h['global_offset']+h['selected_events'] for h in self.headers)
        bytes_needed = count*(3*8+width*first.msg.element_size()+1)
        cap = int(os.environ.get('MSTC_HISTORY_DENSE_MAX_BYTES', str(24*1024**3)))
        if bytes_needed > cap:
            self.dense_receipt.update(reason='capacity fallback',required_bytes=bytes_needed)
            return
        # Heterogeneous malformed source layouts keep their original lazy
        # error boundary through the standard reader.
        for h in self.headers:
            raw = self.source._raw(h['path'])
            if raw.msg.ndim != 2 or raw.msg.shape[1] != width or raw.msg.dtype != first.msg.dtype:
                self.dense_receipt.update(reason='heterogeneous source fallback');return
            if any(getattr(raw,k).dtype != torch.long for k in ('src','dst','t')):
                self.dense_receipt.update(reason='source dtype fallback');return
        raw = {k:torch.empty(count,dtype=torch.long) for k in ('src','dst','t')}
        if parsed == '1':
            sample = self.source.rows(self.headers[0],slice(0,1),self.cfg)
            for field in ('x_src','x_dst','edge_type'):
                value = getattr(sample,field)
                raw[field] = torch.empty((count,value.size(1)),dtype=value.dtype)
        else:raw['msg'] = torch.empty((count,width),dtype=first.msg.dtype)
        raw['valid'] = torch.zeros(count,dtype=torch.bool)
        for h in self.headers:
            original = self.source._raw(h['path'])
            left,n = h['global_offset'],h['selected_events']
            if parsed == '1':
                # Pure static parsing with the ORIGINAL production adapter and
                # every validation check. Done once for all declared normal
                # rows, never used for candidate/history visibility decisions.
                for start in range(0,n,4096):
                    stop = min(n,start+4096)
                    data = self.source.rows(h,slice(start,stop),self.cfg)
                    for field in ('src','dst','t','x_src','x_dst','edge_type'):
                        raw[field][left+start:left+stop].copy_(getattr(data,field))
            else:
                for field in ('src','dst','t','msg'):
                    raw[field][left:left+n].copy_(getattr(original,field)[:n])
            raw['valid'][left:left+n] = True
        self._dense = raw
        content_sha = self._dense_digest(raw)
        self.dense_receipt = dict(enabled=True,bytes=sum(v.numel()*v.element_size() for v in raw.values()),
                                  build_seconds=perf_counter()-mark,config_sha256=config_sha,
                                  source_identity_sha256=source_sha,schema='test-static-history-v2',
                                  content_sha256=content_sha,
                                  layout='parsed' if parsed == '1' else 'raw',rows=count,
                                  scope='original static adapter/validation once on all normal rows' if parsed == '1' else 'raw normal data; original adapter per requested ID set')
        setattr(self.source,storage_key,(self._dense,self.dense_receipt))

    def get_event_values(self, field, event_ids):
        if self._dense is not None and field not in ('src','dst','t','msg','edge_type','x_src','x_dst'):
            saved = self._dense
            try:
                self._dense = None
                self._row_cache.clear();self._row_cache_bytes = 0
                return self.get_event_values(field,event_ids)
            finally:
                self._dense = saved
                self._row_cache.clear();self._row_cache_bytes = 0
        ids = event_ids.detach().cpu().contiguous()
        if self._dense is not None and self.dense_receipt.get('layout') == 'parsed':
            raw = self._dense
            if not ids.numel():raise ValueError('empty historical lookup')
            if (ids < 0).any():raise ValueError('unavailable historical event')
            if (ids >= raw['valid'].numel()).any() or not raw['valid'][ids].all():
                raise ValueError('historical event outside selected source')
            if field == 'msg':
                parts = [raw['x_src'].index_select(0,ids),raw['x_dst'].index_select(0,ids)]
                if 'predict_edge_type' not in self.cfg.detection.gnn_training.decoder.used_methods:
                    parts.append(raw['edge_type'].index_select(0,ids))
                return torch.cat(parts,dim=-1)
            return raw[field].index_select(0,ids)
        key = (ids.dtype, tuple(ids.shape), ids.numpy().tobytes())
        cached = self._row_cache.pop(key, None)
        if cached is not None:
            self._row_cache[key] = cached
            groups = cached[0]
        else:
            groups = self._select_rows(ids)
            size = sum(v.numel()*v.element_size() for _, data, inverse in groups
                       for v in [inverse, *[v for _, v in data.items() if isinstance(v, torch.Tensor)]])
            if size <= self._row_cache_limit:
                while self._row_cache and (len(self._row_cache) >= 4 or self._row_cache_bytes+size > self._row_cache_limit):
                    _, (_, old_size) = self._row_cache.popitem(last=False)
                    self._row_cache_bytes -= old_size
                self._row_cache[key] = (groups, size)
                self._row_cache_bytes += size
        result = None
        for positions, data, inverse in groups:
            values = getattr(data, field)[inverse]
            if result is None:
                result = torch.empty((ids.numel(), *values.shape[1:]), dtype=values.dtype)
            result[positions] = values
        if result is None:
            raise ValueError('empty historical lookup')
        return result

    def _select_rows(self, ids):
        if self._dense is not None:
            if not ids.numel():return []
            raw = self._dense
            if (ids < 0).any():raise ValueError('unavailable historical event')
            if (ids >= raw['valid'].numel()).any() or not raw['valid'][ids].all():
                raise ValueError('historical event outside selected source')
            unique, inverse = torch.unique(ids, sorted=True, return_inverse=True)
            data = TemporalData(**{k:raw[k].index_select(0,unique) for k in ('src','dst','t','msg')})
            if (data.src < 0).any() or (data.dst < 0).any():raise ValueError('negative node identity')
            data.global_event_index = unique.clone()
            data = self.source.adapt(data,self.cfg)
            return [(torch.arange(ids.numel()), data, inverse)]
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

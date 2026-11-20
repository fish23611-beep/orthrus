"""P5-18：只读 mmap 正常 TRAIN/VAL，保留原始节点和事件身份的有界适配。"""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch_geometric.data import TemporalData

from mstc.history_store import HistoryStore

DATASETS = ("THEIA_E3", "THEIA_E5")


def default_root(dataset):
    if dataset not in DATASETS:
        raise ValueError("只允许 THEIA_E3/E5")
    return Path(f"/mnt/datadisk/yby/mstc/artifacts/u4090_e{dataset[-1]}")


def configuration(dataset, output, seed=0, experiment="aux"):
    if experiment not in ("control", "aux", "relation", "fusion"):
        raise ValueError("unknown RCD experiment")
    from config import get_yml_cfg
    root = Path(__file__).resolve().parents[2]
    args = SimpleNamespace(dataset=dataset, model="orthrus", config=str(root / f"config/experiments/mstc_rcd_{experiment}.yml"),
                           cpu=True, from_weights=False, seed=seed, skip_tracing=True, artifact_root=str(output),
                           shared_artifact_readonly=True, resume_checkpoint=None, inference_checkpoint=None)
    with redirect_stdout(io.StringIO()):
        cfg = get_yml_cfg(args)
    cfg.defrost()
    cfg.rcd.seed = seed
    return cfg


class NormalWindowSource:
    """只发现 train/val；全窗口头部计数用于保留生产 global_event_index，正文只取有限前缀。

    mmap 为硬要求；禁止失败后静默全量加载。原始产物永不修改。
    """
    def __init__(self, dataset, root=None):
        if dataset not in DATASETS:
            raise ValueError("只允许 THEIA_E3/E5")
        self.dataset = dataset
        self.root = Path(root) if root is not None else default_root(dataset)
        caches = list(self.root.glob(f"edge_featurization/{dataset}/embed_edges/*/edge_embeds"))
        if len(caches) != 1:
            raise FileNotFoundError(f"需要唯一现有缓存：{self.root}/edge_featurization/{dataset}/embed_edges/*/edge_embeds；发现 {len(caches)}")
        self.cache = caches[0]
        self.paths = {s: sorted(p for p in (self.cache / s).iterdir() if p.is_file()) for s in ("train", "val")}
        self.offsets, self.headers, offset = {}, [], 0
        for split in ("train", "val"):
            for index, path in enumerate(self.paths[split]):
                raw = self._open(path)
                count = raw.src.numel()  # 仅 tensor 头部，不访问未来事件/节点属性。
                self.offsets[path] = offset
                self.headers.append(dict(path=str(path), split=split, index=index, events=count, global_offset=offset))
                offset += count
        self.reads = []
        manifests = list(self.root.glob(f"graph_construction/{dataset}/build_graphs/*/metadata/dataset_manifest.json"))
        if len(manifests) != 1:
            raise FileNotFoundError("缺少唯一 dataset_manifest.json，无法声明语义来源")
        self.manifest_path = manifests[0]
        manifest = json.loads(self.manifest_path.read_text())
        self.provenance = {k: manifest.get(k) for k in ("dataset", "train_files", "val_files", "word2vec_dim", "corpus_scope", "word2vec_model_hash", "preprocess_config_hash")}
        if self.provenance["corpus_scope"] != "train_only":
            raise ValueError("现有固定语义来源不是 train_only；不能静默用于因果 smoke")
        expected = (["graph_2", "graph_3", "graph_4", "graph_5"], ["graph_9"]) if dataset == "THEIA_E3" else (["graph_8", "graph_9", "graph_10"], ["graph_11"])
        if (manifest.get("train_files"), manifest.get("val_files")) != expected:
            raise ValueError("真实 manifest 的 TRAIN/VAL 划分与固定合同不符")
        self.statistics_path = self.root / dataset / "runs/orthrus/seed_0/metadata/time_statistics.json"
        if not self.statistics_path.is_file():
            raise FileNotFoundError(self.statistics_path)

    @staticmethod
    def _open(path):
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)

    def prefix(self, split, max_events, max_windows=2):
        if split not in ("train", "val"):
            raise ValueError("受控入口禁止 TEST")
        if max_events <= 0 or max_windows <= 0:
            raise ValueError("事件数和窗口数必须为正数")
        parts, left = [], max_events
        for path in self.paths[split][:max_windows]:
            if left <= 0:
                break
            raw = self._open(path)
            take = min(left, raw.src.numel())
            if not take:
                continue
            # 仅拷贝请求的行，再调用原特征解析；不物化整个源窗口。
            selected = TemporalData(src=raw.src[:take].clone(), dst=raw.dst[:take].clone(),
                                    t=raw.t[:take].clone(), msg=raw.msg[:take].clone())
            if selected.src.dtype != torch.long or selected.dst.dtype != torch.long:
                raise ValueError("原始节点编号必须为 int64")
            if (selected.src < 0).any() or (selected.dst < 0).any():
                raise ValueError("原始节点编号不得为负数")
            offset = self.offsets[path]
            selected.global_event_index = torch.arange(offset, offset + take, dtype=torch.long)
            parts.append(selected)
            digest = hashlib.sha256()
            for field in ("src", "dst", "t", "msg"):
                digest.update(getattr(selected, field).contiguous().numpy().tobytes())
            self.reads.append(dict(path=str(path), split=split, selected_events=take, source_events=raw.src.numel(),
                                   file_bytes=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns,
                                   selected_tensor_sha256=digest.hexdigest(), global_offset=offset, mmap=True))
            left -= take
        if not parts:
            raise ValueError(f"{split} 无可用事件")
        fields = ("src", "dst", "t", "msg", "global_event_index")
        result = TemporalData(**{k: torch.cat([getattr(p, k) for p in parts]) for k in fields})
        if not bool((result.t[1:] >= result.t[:-1]).all()):
            raise ValueError("TRAIN/VAL 窗口不是因果时间顺序")
        return result

    def adapt(self, raw, cfg, *, owned_rows=False):
        from data_utils import extract_msg_from_data, _inject_event_indices
        from mstc.dataset_views import apply_dataset_view
        result = extract_msg_from_data([raw], cfg)[0]
        _inject_event_indices(result, cfg)
        for field in ("src_type_onehot", "dst_type_onehot", "edge_type"):
            values = getattr(result, field)
            if not (((values == 0) | (values == 1)).all() and (values.sum(-1) == 1).all()):
                raise ValueError(f"{field} 不是合法 one-hot 编码")
        # The full view copies every tensor, but this result already owns its
        # selected rows. Keep the view transformation for the filtering modes.
        if not owned_rows or cfg.dataset_view.mode != 'host_network_full':
            result = apply_dataset_view(result, cfg.dataset_view.mode)
        if not torch.isfinite(result.x_src).all() or not torch.isfinite(result.x_dst).all():
            raise ValueError("固定属性包含非有限值")
        return result


class SelectedHistoryData:
    """稀疏事件 ID 随机读取；只保存已选正常前缀，不读取 TEST。"""
    def __init__(self, *parts):
        fields = ("src", "dst", "t", "msg", "edge_type", "x_src", "x_dst", "src_type", "dst_type")
        self.global_event_index = torch.cat([p.global_event_index for p in parts])
        if not bool((self.global_event_index[1:] > self.global_event_index[:-1]).all()):
            raise ValueError("事件 ID 必须严格递增")
        for field in fields:
            setattr(self, field, torch.cat([getattr(p, field) for p in parts]))
        # 仅对所选正常片段检查角色固定属性；不以未来频率或攻击标签决定采样。
        for node_field, feature_field in (("src", "x_src"), ("dst", "x_dst")):
            seen = {}
            for node, value in zip(getattr(self, node_field).tolist(), getattr(self, feature_field)):
                if node in seen and not torch.equal(seen[node], value):
                    raise ValueError(f"所选片段 {feature_field} 非固定节点属性：{node}")
                seen[node] = value

    def get_event_values(self, field, event_ids):
        ids = event_ids.detach().cpu().contiguous()
        index = torch.searchsorted(self.global_event_index, ids)
        if (index >= self.global_event_index.numel()).any() or not torch.equal(self.global_event_index[index], ids):
            raise ValueError("请求了未选入的历史事件")
        return getattr(self, field)[index]


class IndexedHistoryStore:
    """只压缩历史表存储行，保留采样所见的原始节点 ID 和排序规则。"""
    def __init__(self, node_ids, candidate_capacity, device="cpu"):
        self.node_ids = torch.unique(node_ids.detach().cpu(), sorted=True)
        self.inner = HistoryStore(max(1, self.node_ids.numel()), candidate_capacity, device=device)
        self.candidate_capacity = candidate_capacity

    def local(self, nodes):
        nodes = nodes.detach().cpu().contiguous()
        indices = torch.searchsorted(self.node_ids, nodes)
        if (indices >= self.node_ids.numel()).any() or not torch.equal(self.node_ids[indices], nodes):
            raise ValueError("历史表遇到未登记节点")
        return indices

    def insert(self, src, dst, event_id, timestamp_ns, direction):
        self.inner.insert(self.local(src), self.local(dst), event_id, timestamp_ns, direction)

    def query(self, node_ids, reference_time_ns):
        result = self.inner.query(self.local(node_ids), reference_time_ns.cpu())
        valid = result["neighbor_id"] >= 0
        result["neighbor_id"][valid] = self.node_ids[result["neighbor_id"][valid]]
        result["node_ids"] = node_ids.cpu()
        return result

    def reset_state(self):
        self.inner.reset_state()

    def state_dict(self):
        return dict(inner=self.inner.state_dict(), node_ids=self.node_ids.clone())

    def load_state_dict(self, state):
        if not torch.equal(self.node_ids, state["node_ids"]):
            raise ValueError("历史节点索引身份不匹配")
        self.inner.load_state_dict(state["inner"])


def event_batch(data, start, end):
    result = data[start:end]
    result.edge_index = torch.stack((result.src, result.dst))
    return result

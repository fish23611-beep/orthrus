#!/usr/bin/env python3
"""Step 0 Read-Only Preflight Audit for Path C (THEIA_E5 Seed 0/1/2).

Strictly read-only against existing frozen artifacts. Never compares raw cluster IDs
across seeds; instead quantifies:
  1. Cluster member overlap (Jaccard, overlap coefficient, shared fraction) across seeds
     for the clusters assigned to core attack-chain nodes (706579, 1901451, 32155, 706580).
  2. Centroid cosine similarity & L2 distance between assigned centroids across seeds,
     plus each node's distance to its assigned centroid & margin to 2nd-nearest centroid.
  3. Cluster sizes (TRAIN unique nodes, TRAIN events, VAL/TEST nodes) & global quantization error.
  4. Event-level loss_semantic, loss_fwd, fwd_rank, and loss_type distributions on the
     core attack edge (706579 <-> 1901451) and all events incident to the 4 attack nodes.
  5. Pure-VAL trajectory analysis of val_lt_mean and tail_ratio (val_max / val_top2) across
     epochs for pre-registering the quantitative tail-aware VAL selection objective.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np

ORTHRUS_NEXT = Path("/home/yby/mstc/code/orthrus-next")
if str(ORTHRUS_NEXT / "src") not in sys.path:
    sys.path.insert(0, str(ORTHRUS_NEXT / "src"))

from mstc.phase2_semantic import SemanticPrototypeClusterer

CACHE_DIR = Path("/mnt/datadisk/yby/mstc/artifacts/mstc_phase2_1_v1/features_cache/THEIA_E5")
META_DIR = Path(
    "/mnt/datadisk/yby/mstc/artifacts/u4090_e5/graph_construction/THEIA_E5/build_graphs/"
    "3eb70eba13d9538396c158583c8370762c55ba1c3a9228ca8f30b5d9f5dbeddc/metadata"
)
SEED_DIRS = {
    0: Path("/mnt/datadisk/yby/mstc/artifacts/mstc_phase2_1_v1/THEIA_E5/seed0-12epoch-20261122"),
    1: Path("/mnt/datadisk/yby/mstc/main_comparison/local_seeds/mstc_pids/THEIA_E5/seed1-12epoch"),
    2: Path("/mnt/datadisk/yby/mstc/main_comparison/local_seeds/mstc_pids/THEIA_E5/seed2-12epoch"),
}
OUT_PATH = Path("/home/yby/mstc/code/orthrus/analyses/seed_stability_audit/probe_v1/step0_preflight_results.json")
ATTACK_NODES = [706579, 1901451, 32155, 706580]
NODE_TYPE_NAMES = {0: "subject", 1: "file", 2: "netflow"}


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def main() -> None:
    node_features = np.load(CACHE_DIR / "node_features.npy")
    node_types = np.load(CACHE_DIR / "node_types.npy")
    w2v = node_features[:, 3:].astype(np.float32)

    with (META_DIR / "nodeid2msg.pkl").open("rb") as fh:
        nodeid2msg = pickle.load(fh)

    with np.load(CACHE_DIR / "compact_train.npz") as tr:
        tr_src = tr["src"]
        tr_dst = tr["dst"]
        tr_rel = tr["edge_type_index"]
    with np.load(CACHE_DIR / "compact_val.npz") as va:
        va_src = va["src"]
        va_dst = va["dst"]
    with np.load(CACHE_DIR / "compact_test.npz") as te:
        te_src = te["src"]
        te_dst = te["dst"]
        te_rel = te["edge_type_index"]

    train_unique = np.unique(np.concatenate([tr_src, tr_dst]))
    train_unique_set = set(int(x) for x in train_unique.tolist())
    val_unique = np.unique(np.concatenate([va_src, va_dst]))
    test_unique = np.unique(np.concatenate([te_src, te_dst]))

    # TRAIN event counts per node (endpoint appearances)
    tr_node_ev_counts = np.bincount(np.concatenate([tr_src, tr_dst]), minlength=len(node_types))
    te_node_ev_counts = np.bincount(np.concatenate([te_src, te_dst]), minlength=len(node_types))

    # Load all 3 seed clusterers & assignments
    clusterers: dict[int, SemanticPrototypeClusterer] = {}
    assignments: dict[int, np.ndarray] = {}
    test_scores: dict[int, dict[str, np.ndarray]] = {}
    val_scores: dict[int, dict[str, np.ndarray]] = {}

    for s, sdir in SEED_DIRS.items():
        cdict = json.loads((sdir / "clusterer.json").read_text(encoding="utf-8"))
        cl = SemanticPrototypeClusterer.from_dict(cdict)
        clusterers[s] = cl
        assignments[s] = cl.assign(node_features, node_types)
        with np.load(sdir / "test_eval" / "test_event_scores.npz") as tnpz:
            test_scores[s] = {k: tnpz[k] for k in ("srcnode", "dstnode", "edge_type_index", "loss_type", "loss_semantic", "loss_fwd", "fwd_rank", "score_phase2")}
        with np.load(sdir / "frozen" / "normal_val_raw.npz") as vnpz:
            val_scores[s] = {k: vnpz[k] for k in ("loss_type", "loss_semantic", "loss_fwd", "score_phase2")}

    # Also evaluate deterministic preprocessing baseline (random_state=0, n_init=10) on TRAIN unique nodes
    from sklearn.cluster import MiniBatchKMeans

    det_centers: dict[int, np.ndarray] = {}
    det_mse: dict[str, float] = {}
    seed_mse: dict[int, dict[str, float]] = {s: {} for s in (0, 1, 2)}

    for nt in (0, 1, 2):
        nt_train_nodes = train_unique[node_types[train_unique] == nt]
        sub = w2v[nt_train_nodes]
        k = {0: 64, 1: 128, 2: 64}[nt]
        for s in (0, 1, 2):
            c_mat = clusterers[s].centers[nt]
            local_cid = assignments[s][nt_train_nodes] - clusterers[s].type_offsets[nt]
            sq = np.sum((sub - c_mat[local_cid]) ** 2, axis=1)
            seed_mse[s][NODE_TYPE_NAMES[nt]] = float(np.mean(sq))

        km10 = MiniBatchKMeans(
            n_clusters=k,
            batch_size=max(k, min(4096, len(sub))),
            random_state=0 + nt,
            n_init=10,
        ).fit(sub)
        det_centers[nt] = np.asarray(km10.cluster_centers_, dtype=np.float32)
        # Assign using exact squared Euclidean nearest center
        d2 = np.sum(sub**2, axis=1, keepdims=True) + np.sum(det_centers[nt] ** 2, axis=1)[None, :] - 2.0 * (sub @ det_centers[nt].T)
        det_mse[NODE_TYPE_NAMES[nt]] = float(np.mean(np.maximum(np.min(d2, axis=1), 0.0)))

    # Per-attack-node clustering & centroid forensics (strictly cluster-ID invariant)
    node_forensics: dict[str, Any] = {}
    for nid in ATTACK_NODES:
        nt = int(node_types[nid])
        vec = w2v[nid]
        msg = nodeid2msg.get(nid, {})
        per_seed: dict[str, Any] = {}
        train_members_by_seed: dict[int, set[int]] = {}
        all_members_by_seed: dict[int, set[int]] = {}
        centroid_by_seed: dict[int, np.ndarray] = {}

        nt_train_nodes = train_unique[node_types[train_unique] == nt]
        nt_all_nodes = np.flatnonzero(node_types == nt)

        for s in (0, 1, 2):
            cl = clusterers[s]
            gid = int(assignments[s][nid])
            lid = gid - cl.type_offsets[nt]
            c_mat = cl.centers[nt]
            centroid = c_mat[lid]
            centroid_by_seed[s] = centroid

            dists = np.linalg.norm(c_mat - vec[None, :], axis=1)
            order = np.argsort(dists)
            d1 = float(dists[order[0]])
            d2 = float(dists[order[1]])
            margin = d2 - d1
            cos_to_centroid = cosine_sim(vec, centroid)

            # Member sets (TRAIN unique nodes of same type, and all nodes of same type)
            tr_mem = nt_train_nodes[assignments[s][nt_train_nodes] == gid]
            all_mem = nt_all_nodes[assignments[s][nt_all_nodes] == gid]
            train_members_by_seed[s] = set(int(x) for x in tr_mem.tolist())
            all_members_by_seed[s] = set(int(x) for x in all_mem.tolist())

            # Cluster event counts in TRAIN and TEST
            tr_ev_sum = int(tr_node_ev_counts[tr_mem].sum()) if len(tr_mem) else 0
            te_ev_sum = int(te_node_ev_counts[all_mem].sum()) if len(all_mem) else 0

            # Sample representative TRAIN node messages in this cluster (top 5 by TRAIN event count)
            top_tr = tr_mem[np.argsort(-tr_node_ev_counts[tr_mem])[:5]] if len(tr_mem) else []
            top_tr_msgs = [
                {
                    "nid": int(x),
                    "tr_events": int(tr_node_ev_counts[x]),
                    "msg": str(nodeid2msg.get(int(x), ""))[:120],
                }
                for x in top_tr
            ]

            per_seed[f"seed{s}"] = {
                "train_cluster_size_nodes": len(train_members_by_seed[s]),
                "all_cluster_size_nodes": len(all_members_by_seed[s]),
                "train_cluster_endpoint_events": tr_ev_sum,
                "test_cluster_endpoint_events": te_ev_sum,
                "node_dist_to_centroid_l2": round(d1, 6),
                "node_dist_to_2nd_centroid_l2": round(d2, 6),
                "margin_2nd_minus_1st": round(margin, 6),
                "node_cos_to_centroid": round(cos_to_centroid, 6),
                "centroid_norm": round(float(np.linalg.norm(centroid)), 6),
                "top_train_members": top_tr_msgs,
            }

        # Pairwise seed comparison WITHOUT comparing cluster IDs
        pairwise: dict[str, Any] = {}
        for a, b in ((0, 1), (0, 2), (1, 2)):
            ta, tb = train_members_by_seed[a], train_members_by_seed[b]
            aa, ab = all_members_by_seed[a], all_members_by_seed[b]
            tr_inter = len(ta & tb)
            tr_union = len(ta | tb)
            all_inter = len(aa & ab)
            all_union = len(aa | ab)
            ca, cb = centroid_by_seed[a], centroid_by_seed[b]
            pairwise[f"s{a}_vs_s{b}"] = {
                "train_member_jaccard": round(tr_inter / max(tr_union, 1), 6),
                "train_member_overlap_coef": round(tr_inter / max(min(len(ta), len(tb)), 1), 6),
                "train_member_intersection": tr_inter,
                "train_sizes": [len(ta), len(tb)],
                "all_member_jaccard": round(all_inter / max(all_union, 1), 6),
                "all_member_overlap_coef": round(all_inter / max(min(len(aa), len(ab)), 1), 6),
                "centroid_cosine_sim": round(cosine_sim(ca, cb), 6),
                "centroid_l2_dist": round(float(np.linalg.norm(ca - cb)), 6),
            }

        node_forensics[str(nid)] = {
            "node_id": nid,
            "node_type": NODE_TYPE_NAMES[nt],
            "msg": str(msg)[:200],
            "in_train": nid in train_unique_set,
            "train_endpoint_events": int(tr_node_ev_counts[nid]),
            "test_endpoint_events": int(te_node_ev_counts[nid]),
            "w2v_norm": round(float(np.linalg.norm(vec)), 6),
            "per_seed": per_seed,
            "pairwise_id_invariant": pairwise,
        }

    # Global pairwise Adjusted Rand Index (ARI) and Normalized Mutual Information (NMI) per node type across S0/S1/S2
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    global_clustering_agreement: dict[str, Any] = {}
    for nt in (0, 1, 2):
        nt_train_nodes = train_unique[node_types[train_unique] == nt]
        ag = {}
        for a, b in ((0, 1), (0, 2), (1, 2)):
            la = assignments[a][nt_train_nodes]
            lb = assignments[b][nt_train_nodes]
            ag[f"s{a}_vs_s{b}"] = {
                "ARI_train": round(float(adjusted_rand_score(la, lb)), 6),
                "NMI_train": round(float(normalized_mutual_info_score(la, lb)), 6),
            }
        global_clustering_agreement[NODE_TYPE_NAMES[nt]] = {
            "n_train_nodes": int(len(nt_train_nodes)),
            "agreement": ag,
        }

    # Core attack edge (706579 <-> 1901451) and all incident attack-chain edges loss distributions
    edge_forensics: dict[str, Any] = {}
    edge_queries = {
        "core_706579_1901451": lambda s, d: ((s == 706579) & (d == 1901451)) | ((s == 1901451) & (d == 706579)),
        "pair_32155_706580": lambda s, d: ((s == 32155) & (d == 706580)) | ((s == 706580) & (d == 32155)),
        "incident_706579": lambda s, d: (s == 706579) | (d == 706579),
        "incident_1901451": lambda s, d: (s == 1901451) | (d == 1901451),
        "incident_32155": lambda s, d: (s == 32155) | (d == 32155),
        "incident_706580": lambda s, d: (s == 706580) | (d == 706580),
    }
    for name, fn in edge_queries.items():
        q_res: dict[str, Any] = {}
        for s in (0, 1, 2):
            ts = test_scores[s]
            mask = fn(ts["srcnode"], ts["dstnode"])
            cnt = int(mask.sum())
            if cnt == 0:
                q_res[f"seed{s}"] = {"count": 0}
                continue
            lt = ts["loss_type"][mask]
            ls = ts["loss_semantic"][mask]
            lf = ts["loss_fwd"][mask]
            fr = ts["fwd_rank"][mask]
            rels = ts["edge_type_index"][mask]
            srcs = ts["srcnode"][mask]
            dsts = ts["dstnode"][mask]
            rec: dict[str, Any] = {
                "count": cnt,
                "loss_type": {
                    "min": round(float(lt.min()), 4),
                    "median": round(float(np.median(lt)), 4),
                    "mean": round(float(lt.mean()), 4),
                    "max": round(float(lt.max()), 4),
                },
                "loss_semantic": {
                    "min": round(float(ls.min()), 4),
                    "median": round(float(np.median(ls)), 4),
                    "mean": round(float(ls.mean()), 4),
                    "max": round(float(ls.max()), 4),
                },
                "loss_fwd": {
                    "min": round(float(lf.min()), 4),
                    "median": round(float(np.median(lf)), 4),
                    "mean": round(float(lf.mean()), 4),
                    "max": round(float(lf.max()), 4),
                },
                "fwd_rank": {
                    "min": int(fr.min()),
                    "median": float(np.median(fr)),
                    "max": int(fr.max()),
                },
            }
            if cnt <= 20:
                rec["events"] = [
                    {
                        "src": int(srcs[i]),
                        "dst": int(dsts[i]),
                        "rel": int(rels[i]),
                        "loss_type": round(float(lt[i]), 4),
                        "loss_semantic": round(float(ls[i]), 4),
                        "loss_fwd": round(float(lf[i]), 4),
                        "fwd_rank": int(fr[i]),
                    }
                    for i in range(cnt)
                ]
            q_res[f"seed{s}"] = rec
        edge_forensics[name] = q_res

    # Check VAL semantic & type loss means across seeds (for context on best_epoch coupling)
    val_global_means = {}
    for s in (0, 1, 2):
        vs = val_scores[s]
        val_global_means[f"seed{s}"] = {
            "val_loss_type_mean": round(float(vs["loss_type"].mean()), 6),
            "val_loss_semantic_mean": round(float(vs["loss_semantic"].mean()), 6),
            "val_loss_fwd_mean": round(float(vs["loss_fwd"].mean()), 6),
            "val_score_phase2_mean": round(float(vs["score_phase2"].mean()), 6),
        }

    # Check training history epochs (val_lt vs val_sem drift) from frozen_val_manifest.json
    epoch_trajectories = {}
    for s, sdir in SEED_DIRS.items():
        mf = json.loads((sdir / "frozen_val_manifest.json").read_text(encoding="utf-8"))
        epoch_trajectories[f"seed{s}"] = {
            "best_epoch": mf["best_epoch"],
            "epochs": [
                {
                    "ep": e["epoch"],
                    "val_lt": round(float(e["val_loss_type"]), 6),
                    "val_sem": round(float(e["val_loss_semantic"]), 6),
                    "val_p2": round(float(e["val_score_phase2"]), 6),
                }
                for e in mf["epochs_history"]
            ],
        }

    # Batch size audit summary from code inspection
    code_audit = {
        "train_batch_size_frozen": 1024,
        "val_infer_batch_size_frozen": 1024,
        "val_infer_callsite": "/home/yby/mstc/code/orthrus-next/scripts/run_mstc_phase2_semantic.py:L593",
        "test_infer_batch_size_frozen": 2048,
        "test_infer_callsite_1": "/home/yby/mstc/code/orthrus-next/scripts/run_mstc_phase2_semantic.py:L700",
        "test_infer_callsite_2": "/mnt/datadisk/yby/mstc/main_comparison/local_seeds/run_mstc_seed.py:L68",
        "commit_history_batch_invariant": True,
        "commit_history_reason": "HistoryStore keeps top-candidate_capacity per node ordered by (timestamp_ns desc, event_id desc); post-split history state after full TRAIN replay is associative and independent of replay chunk size, whereas intra-split inference batch boundaries determine whether earlier events within the same batch are visible to later events.",
        "type_label_smoothing_eval_disabled_in_model_py": True,
        "type_label_smoothing_callsite": "/home/yby/mstc/code/orthrus-next/src/model.py:L478 (type_ls = self.type_label_smoothing if (self.training and not inference) else 0.0)",
    }

    payload = {
        "dataset": "THEIA_E5",
        "quantization_mse_train": {
            "seed0_n_init3": seed_mse[0],
            "seed1_n_init3": seed_mse[1],
            "seed2_n_init3": seed_mse[2],
            "det_rs0_n_init10": det_mse,
        },
        "global_clustering_agreement_train": global_clustering_agreement,
        "attack_node_clustering_forensics": node_forensics,
        "attack_edge_loss_forensics": edge_forensics,
        "val_global_means": val_global_means,
        "epoch_trajectories_val_only": epoch_trajectories,
        "code_path_audit": code_audit,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH}")
    print("\n=== QUANTIZATION MSE (TRAIN) ===")
    print(json.dumps(payload["quantization_mse_train"], indent=2))
    print("\n=== GLOBAL AGREEMENT (ARI / NMI on TRAIN) ===")
    print(json.dumps(global_clustering_agreement, indent=2))
    print("\n=== ATTACK NODE ID-INVARIANT CLUSTERING SUMMARY ===")
    for nid in ATTACK_NODES:
        nf = node_forensics[str(nid)]
        print(f"\nNode {nid} ({nf['node_type']}, in_train={nf['in_train']}, tr_ev={nf['train_endpoint_events']}, te_ev={nf['test_endpoint_events']}): {nf['msg'][:90]}")
        for s in (0, 1, 2):
            ps = nf["per_seed"][f"seed{s}"]
            print(f"  S{s}: tr_sz={ps['train_cluster_size_nodes']:5d}, all_sz={ps['all_cluster_size_nodes']:6d}, tr_ev={ps['train_cluster_endpoint_events']:8d}, d1={ps['node_dist_to_centroid_l2']:.4f}, margin={ps['margin_2nd_minus_1st']:.4f}, cos={ps['node_cos_to_centroid']:.4f}")
        for pair, pv in nf["pairwise_id_invariant"].items():
            print(f"  {pair}: tr_Jacc={pv['train_member_jaccard']:.4f}, tr_Ovlp={pv['train_member_overlap_coef']:.4f}, all_Jacc={pv['all_member_jaccard']:.4f}, c_cos={pv['centroid_cosine_sim']:.4f}, c_L2={pv['centroid_l2_dist']:.4f}")
    print("\n=== CORE ATTACK EDGE & PAIR LOSS DISTRIBUTIONS ===")
    for k in ("core_706579_1901451", "pair_32155_706580"):
        print(f"\n{k}:")
        print(json.dumps(edge_forensics[k], indent=2))


if __name__ == "__main__":
    main()

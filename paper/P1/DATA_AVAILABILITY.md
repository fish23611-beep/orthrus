# Data and model availability

Use [DARPA Transparent Computing](https://github.com/darpa-i2o/Transparent-Computing) Engagements 3 and 5 and the pinned [ground truth](https://github.com/ProvenanceAnalytics/ground-truth). Follow the source terms. This distribution omits raw events, host strings, databases, credentials, private environments and server caches. Permission to redistribute all original logs and token vocabularies was not established. The Word2Vec objects can retain path and command tokens. We provide TRAIN-only fitting code and numerical template embeddings instead.

The [data manifests](data/) fingerprint the six source manifest.json files for V2. These source hashes do not cover each individual Parquet partition. Use the [split definition](../../experiments/stage9g/phase2b_tc6_v1/preflight/20261218_160900_tc6_preflight_v1/resolved_splits.json) and [evaluation manifest](../../experiments/p1/phase2b_tc6_stage7/20261220_stage7_v1/benchmark_manifest.json). The custom time split uses Eastern time and strict daily bounds. Each of the six lowercase directories under TC_DATASETS contains manifest.json and event_table, subject_node_table, file_node_table and netflow_node_table Parquet partitions. Generate these with the [PIDSMaker preprocessing tools](https://github.com/ubc-provenance/PIDSMaker/tree/e5a6f0cb0b3e835f0dfc01fcc80662067c7730d9/dataset_preprocessing). The historical [database parsers](../../src/create_database) are also included. In the upstream environment, for example,

```bash
for family in THEIA CADETS CLEARSCOPE; do
  for n in 3 5; do
    python dataset_preprocessing/darpa_tc/build_dataset_e$n.py orthrus "${family}_E$n" --raw_dir "$RAW_DIR"
  done
done
```

Use the upstream database export for your installation and verify the resulting schema. The original PostgreSQL export environment has not been reconstructed here. Check manifest bytes with `sha256sum -c /absolute/path/to/paper/P1/data/DATASETS_SHA256SUMS` from the dataset directory. Regeneration can change export timestamps.

## CLEARSCOPE V2

Use the official [PIDSMaker V2 partitions](https://huggingface.co/datasets/pidsmaker/datasets/tree/v2). The corrected netflow tables map remoteAddress and remotePort to dst_addr and dst_port. The other 33 partitions remain unchanged. From the repository root, with the original six PIDSMaker folders under $ORIGINAL, create a new mixed data root.

```bash
export TC_DATASETS="$PWD/experiments/v2_netflow_ab/datasets_v2"
python experiments/v2_netflow_ab/prepare_netflow.py --source "$ORIGINAL" --online --out "$TC_DATASETS"
for d in cadets_e3 cadets_e5 theia_e3 theia_e5; do ln -s "$ORIGINAL/$d" "$TC_DATASETS/$d"; done
python experiments/v2_netflow_ab/prepare_netflow.py --check-only --out "$TC_DATASETS"
```

[Model inventory](manifests/model_manifest.json) covers 30 relation and 30 context checkpoints. The [asset inventory](manifests/asset_manifest.csv) includes two summaries per run. The ten CLEARSCOPE pairs use V2. Rebuild missing weights with Level 3. The historical [release](https://github.com/fish23611-beep/orthrus/releases/tag/causalite-v2.3), download.sh and RELEASE/SCORE checksum lists describe earlier arrays. CLEARSCOPE scores from that archive are obsolete. Regenerate node scores using the [run guide](REPRODUCIBILITY.md).

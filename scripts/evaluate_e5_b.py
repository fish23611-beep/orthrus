"""E5-B seed 0: frozen release implementation, separate preflight and detached TEST.

No training. Calibration/threshold fitting only in preflight on normal VAL.
The worker opens labels only after all event scores are exported by the shared evaluator.
"""
import argparse
import csv
import gc
import hashlib
import json
import math
import os
import pickle
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import torch
from mstc.paired_data import PairedWindowSource, MappedHistory, sha256
from mstc.paired_experiment import (config_for, write_json, now, select_references,
                                    validate_config, parameter_digests)
from mstc.experiment_utils import sanitized_config, stable_config_hash
from mstc import paired_evaluation as pe
from mstc.metrics import compute_classification_metrics

RELEASE = Path('/home/yby/mstc/code/orthrus-stage3-e5-release-20261116')
RELEASE_GIT = '44cea4c0731e2ed1468fa84b2edf18e22b4ce298'
TRAIN = Path('/mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E5_formal_seed0_v1/THEIA_E5')
RUN = TRAIN / 'seed_0'
EXPECTED_SHA = 'c437040560345f54bfb7c40004a230a7f565a559117159636d9f98a9b7aadda8'
CONFIG_SHA = '34a5b2c7acaaf4a263c7ade22321b5a76b25e9a1bf15be1c0b7c7b2fd5edcdfe'
GPU_UUID = 'GPU-78802eaf-12bf-2a2a-7c9d-22839c0b1162'
OUTPUT = Path('/mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E5_TEST_B_seed0_v1')
GT_REL = 'Ground_Truth/darpa/darpa/E5-THEIA/node_THEIA_1_Firefox_Drakon_APT_BinFmt_Elevate_Inject.csv'
PROTOCOL = dict(dataset='THEIA_E5', model='B', seed=0, batch_size=512,
    score='loss_type (Type CE) only; -log(max(hierarchical empirical tail p,1e-12))',
    calibration='normal VAL; leave one out for VAL; triplet >=100, type-pair >=200, relation fallback',
    aggregation='mean of largest 5 endpoint scores, include src+dst; preserve self-loop endpoint multiplicity',
    threshold='normal VAL node score quantile .999; strict score > threshold',
    selection='minimum normal VAL joint loss; earliest epoch on ties; frozen epoch 6',
    history='Reset + complete TRAIN replay before VAL; Reset + complete TRAIN+VAL replay before TEST; score then commit per original microbatch',
    labels='DARPA UUID node ground truth; all other TEST-observed nodes negative under frozen closed-world protocol',
    event_labels='endpoint-derived proxy only, auxiliary, not official event ground truth',
    test_status='EXPLORATORY_CONDITIONAL', precision='original float32, no autocast, no TF32 override')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def git(path=ROOT):
    return subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()


def fingerprint(path):
    p = Path(path); st = p.stat()
    return dict(path=str(p.resolve()), bytes=st.st_size, mtime_ns=st.st_mtime_ns, sha256=sha256(p))


class Progress:
    def __init__(self, out, mode):
        self.out = out
        self.state = dict(status='PREFLIGHT' if mode == 'preflight' else 'RUNNING',
            pid=os.getpid(), started_at=now(), dataset='THEIA_E5', model='B', seed=0,
            physical_gpu_id=1, gpu_uuid=GPU_UUID, internal_device='cuda:0', test_read=False)
        self.update(stage='INITIALIZING')

    def update(self, **values):
        self.state.update(values, updated_at=now())
        write_json(self.out / 'status.json', self.state)
        with (self.out / 'progress.jsonl').open('a') as f:
            f.write(json.dumps(self.state, ensure_ascii=False) + '\n')
        print(json.dumps(values, ensure_ascii=False), flush=True)


def training_identity(out):
    require(socket.gethostname() == 'u4090', 'wrong host')
    require(git(RELEASE) == RELEASE_GIT, 'release Git mismatch')
    require(not subprocess.check_output(['git','-C',str(RELEASE),'status','--porcelain'], text=True), 'release modified')
    contract = read(RUN / 'experiment_contract.json')
    manifest = read(RUN / 'B/training_manifest.json')
    audit = read(TRAIN / 'launcher/final_audit.json')
    status = read(RUN / 'status.json')
    require((TRAIN / 'launcher/exit_code').read_text().strip() == '0', 'training exit code')
    require(audit['status'] == 'COMPLETED' and str(audit['exit_code']) == '0', 'training final audit')
    require(status['status'] == 'PASS' and status['stage'] == 'TRAIN_VAL_COMPLETE' and not status['test_read'], 'training status')
    require(status['git_commit'] == RELEASE_GIT and status['epoch'] == 6, 'training release/epoch')
    require(manifest['complete'] and [e['epoch'] for e in manifest['epochs']] == list(range(1,7)), 'six epochs not complete')
    require(select_references(manifest['epochs'], 'B') == manifest['selection'] == audit['selection'], 'checkpoint selection')
    ref = manifest['selection']['primary']
    require(ref['epoch'] == 6 and ref['model'] == 'B' and ref['config_hash'] == CONFIG_SHA, 'checkpoint metadata')
    require(Path(ref['path']) == RUN / 'B/epoch_006/checkpoint.pt', 'checkpoint path')
    require(ref['sha256'] == EXPECTED_SHA and sha256(ref['path']) == EXPECTED_SHA, 'checkpoint SHA256')
    require(manifest['epochs'][-1]['val_joint_loss'] == 0.5422699644989536, 'VAL joint loss')
    epoch_audits = []
    for e in manifest['epochs']:
        pe.check_ref(e['checkpoint'])
        a = read(TRAIN / f"launcher/epoch_{e['epoch']:03d}_audit.json")
        require(a.get('status') == 'PASS', f"epoch {e['epoch']} audit")
        epoch_audits.append(fingerprint(TRAIN / f"launcher/epoch_{e['epoch']:03d}_audit.json"))
    for rel, h in contract['code_sha256'].items():
        require(sha256(ROOT / rel) == h == sha256(RELEASE / rel), 'frozen code mismatch: '+rel)
    cfg = config_for('THEIA_E5', out / 'B', 'B', 6)
    validate_config(cfg, 'B')
    require(sanitized_config(cfg) == contract['resolved']['B'], 'resolved config mismatch')
    require(stable_config_hash(cfg) == CONFIG_SHA, 'config hash mismatch')
    native = []
    for name in ('_rcd_native', '_exact_rows', '_exact_accum_cuda'):
        p = ROOT / 'src/mstc' / (name + '.build.json'); b = read(p)
        binary, = (ROOT / 'src/mstc').glob(name + '*.so')
        require(sha256(binary) == b['binary_sha256'], 'native binary mismatch')
        require(sha256(RELEASE / 'src/mstc' / binary.name) == sha256(binary), 'release native binary mismatch')
        require(any(sha256(q) == b['source_sha256'] for q in (ROOT / 'src/mstc/native').glob('*') if q.is_file()), 'native source mismatch')
        for dep, h in b.get('dependency_sha256', {}).items():
            require(sha256(ROOT / 'src/mstc/native' / dep) == h, 'native dependency mismatch')
        native.extend([fingerprint(p), fingerprint(binary)])
    return cfg, contract, ref, dict(status='PASS', release_git=RELEASE_GIT,
        checkpoint=ref, val_joint_loss=manifest['epochs'][-1]['val_joint_loss'], epochs=6,
        epoch_audits=epoch_audits, native=native,
        inputs=[fingerprint(RUN / p) for p in ('experiment_contract.json','B/training_manifest.json','status.json')] +
               [fingerprint(TRAIN / 'launcher/final_audit.json'), fingerprint(ref['path'])])


def audit_labels(metadata, observed_ids):
    def load(name):
        with (metadata / name).open('rb') as f:
            return pickle.load(f)
    mapping, inverse = load('uuid_to_node_id.pkl'), load('node_id_to_uuid.pkl')
    require(len(mapping) == len(inverse), 'UUID map sizes differ')
    require(all(inverse.get(int(n)) == u for u,n in mapping.items()), 'UUID map not bijective')
    require(all(int(n) in inverse for n in observed_ids), 'observed node missing UUID mapping')
    gt_path = RELEASE / GT_REL
    with gt_path.open(newline='') as f:
        rows = list(csv.reader(f))
    require(rows and all(row[0] in mapping for row in rows), 'DARPA UUID missing mapping')
    mapped = {int(mapping[row[0]]) for row in rows}
    labels = set(map(int, load('ground_truth_nodes.pkl')))
    require(mapped == labels, 'DARPA UUID/cache labels differ')
    attacks = load('attack_to_nodes.pkl')
    require(set().union(*(set(map(int,v)) for v in attacks.values())) == labels, 'attack scenario labels differ')
    return dict(status='PASS', csv_rows=len(rows), positive_nodes=len(labels),
        labels=sorted(labels), mapping_nodes=len(mapping), uuid_bijection=True,
        ground_truth_in_test=len(labels & observed_ids), ground_truth_outside_test=sorted(labels-observed_ids),
        ground_truth_path=str(metadata/'ground_truth_nodes.pkl'),
        ground_truth_sha256=sha256(metadata/'ground_truth_nodes.pkl'),
        sources=[fingerprint(p) for p in [gt_path, *[metadata/n for n in ('uuid_to_node_id.pkl','node_id_to_uuid.pkl','ground_truth_nodes.pkl','attack_to_nodes.pkl')]]],
        node_label_policy=PROTOCOL['labels'], event_label_policy=PROTOCOL['event_labels'])


def audit_data(source, contract, progress):
    require(source.identity() == contract['source_identity'], 'normal source identity changed')
    require(source.order_hash() == contract['train_order_sha256'], 'TRAIN order changed')
    inventory = {}; windows = []; test_nodes = set(); previous = None; offset = 0
    for split in ('train','val','test'):
        paths = sorted((source.cache/split).iterdir())
        require(all(p.is_file() for p in paths), 'unexpected split directory')
        events = 0; nodes = set(); batches = 0
        for i,p in enumerate(paths):
            raw = source._open(p); n = raw.src.numel()
            require(n > 0 and raw.dst.numel() == raw.t.numel() == n and len(raw.msg) == n, 'invalid window geometry')
            require(raw.src.dtype == raw.dst.dtype == raw.t.dtype == torch.int64, 'source dtype')
            require(bool((raw.t[1:] >= raw.t[:-1]).all()), 'event order inversion')
            require(previous is None or int(raw.t[0]) >= previous, 'cross-window/split time inversion')
            require(bool((raw.src >= 0).all() and (raw.dst >= 0).all()), 'invalid node ID')
            require(bool(torch.isfinite(raw.msg).all()), 'nonfinite source features')
            previous = int(raw.t[-1]); nodes.update(torch.unique(torch.cat((raw.src,raw.dst))).tolist())
            receipt = fingerprint(p)
            receipt.update(split=split, index=i, events=n, global_offset=offset,
                first_time=int(raw.t[0]), last_time=previous, batches=(n+511)//512,
                msg_dtype=str(raw.msg.dtype), msg_shape=list(raw.msg.shape))
            windows.append(receipt); events += n; offset += n; batches += (n+511)//512
            if i == 0 or (i+1)%10 == 0 or i+1 == len(paths):
                progress.update(stage='DATA_SHA_AND_ORDER_AUDIT', split=split, windows=i+1,
                                total_windows=len(paths), events=events)
        inventory[split] = dict(events=events, windows=len(paths), nodes=len(nodes), batches=batches,
            first_time=next(w['first_time'] for w in windows if w['split']==split),last_time=previous)
        if split == 'test':
            test_nodes = nodes
    require(inventory['train']['events'] == 12385364 and inventory['val']['events'] == 3965758, 'normal count changed')
    return dict(status='PASS', inventory=inventory, windows=windows,
                manifest=fingerprint(source.manifest_path), statistics=fingerprint(source.statistics_path),
                protocol='full uncapped windows; chronological; unchanged source-window batches of 512'), test_nodes


def check_frozen(out, cfg, source, ref):
    frozen = read(out/'frozen_evaluation.json'); profile = frozen['profiles']['B']
    require(frozen['stage'] == 'FROZEN_EVALUATION' and frozen['test_read'] is False, 'invalid freeze')
    require(frozen['source_identity'] == source.identity(), 'data changed after freeze')
    require(profile['checkpoint'] == ref == frozen['primary_b_checkpoint'], 'frozen checkpoint changed')
    require(profile['config'] == sanitized_config(cfg) and profile['names'] == ['B'], 'frozen config changed')
    require(not profile['test_read'], 'profile leaked TEST')
    require(sha256(profile['calibrator']) == profile['calibrator_sha256'], 'calibrator changed')
    threshold = out/'frozen/B/B/node_threshold.json'
    require(sha256(threshold) == profile['threshold_sha256']['B'], 'threshold changed')
    t = read(threshold)
    require(t['threshold'] == profile['thresholds']['B'] and t['quantile'] == .999 and
            t['reference'] == 'normal_VAL event LOO' and t['score_mode'] == 'type', 'threshold protocol')
    require(math.isfinite(t['threshold']) and math.isfinite(frozen['event_threshold']), 'nonfinite threshold')
    return frozen, profile


def instrument(source, cfg, out, progress):
    """Observe shared implementation without changing batches, tensors or commit order."""
    original_batches = source.batches
    def batches(split, config):
        count = 0
        for i,b in enumerate(original_batches(split,config),1):
            count += b.num_events
            if i==1 or i%1000==0:
                progress.update(stage=progress.state.get('stage'), active_split=split,
                                source_batches=i, source_events=count)
            yield b
    source.batches = batches
    original_replay = pe.replay
    original_score = pe.score_batches
    def replay(model, src, config, splits=('train',)):
        progress.update(stage='RESET_FULL_'+'_'.join(splits).upper()+'_REPLAY', batches=0, events=0)
        before = parameter_digests(model)
        r = original_replay(model,src,config,splits)
        expected = sum(h['selected_events'] for h in src.active if h['split'] in splits)
        require(r['events']==expected, 'incomplete causal replay')
        require(before == parameter_digests(model), 'model parameters changed in replay')
        with (out/'replay_receipts.jsonl').open('a') as f:
            f.write(json.dumps(dict(r,splits=list(splits),reset=True,parameters_unchanged=True))+'\n')
        return r
    def score(model, src, config, split, full, device, tracker=None):
        progress.update(stage=split.upper()+'_CAUSAL_SCORING', split=split,batches=0,events=0)
        before = parameter_digests(model); count=0; previous=None
        headers = [h for h in src.active if h['split']==split]
        first = headers[0]['global_offset']; expected = sum(h['selected_events'] for h in headers)
        for i,chunk in enumerate(original_score(model,src,config,split,full,device,tracker),1):
            require(len(chunk)>0, 'empty score chunk')
            require([r['event_index'] for r in chunk] == list(range(first+count,first+count+len(chunk))), 'scoring order/coverage')
            require(previous is None or chunk[0]['time'] >= previous, 'scoring time inversion')
            previous=chunk[-1]['time'];count+=len(chunk)
            if i==1 or i%100==0:
                progress.update(stage=split.upper()+'_CAUSAL_SCORING',split=split,batches=i,events=count,expected_events=expected)
            yield chunk
        require(count == expected, 'scoring event coverage')
        require(before == parameter_digests(model), 'model weights changed during inference')
        progress.update(stage=split.upper()+'_SCORING_DONE',events=count,batches=i)
    pe.replay, pe.score_batches = replay, score
    import data_utils
    original_load = data_utils.load_training_checkpoint
    def load(model, path, **kwargs):
        require(Path(path)==RUN/'B/epoch_006/checkpoint.pt' and sha256(path)==EXPECTED_SHA, 'wrong loaded checkpoint')
        result = original_load(model,path,**kwargs)
        require(all(p.dtype == torch.float32 for p in model.parameters()), 'model precision changed')
        progress.update(checkpoint_loaded=True, checkpoint_sha256=EXPECTED_SHA,
                        checkpoint_path=str(path), stage='CHECKPOINT_LOADED',
                        gpu_name=torch.cuda.get_device_name(0))
        return result
    data_utils.load_training_checkpoint = load
    return original_replay, original_score, original_load, original_batches


def environment():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='1', 'must use physical GPU 1')
    require(os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8', 'deterministic CUBLAS config')
    torch.set_num_threads(1); torch.cuda.set_device(0)
    return dict(git=git(), python=sys.executable, python_version=platform.python_version(),
        torch_version=torch.__version__, cuda_version=torch.version.cuda,
        device=str(torch.device('cuda:0')), physical_gpu_id=1, gpu_uuid=GPU_UUID,
        environment={k:v for k,v in os.environ.items() if k.startswith(('MSTC_','CUDA_','CUBLAS_','OMP_','MKL_','OPENBLAS_','WANDB_','PYTHON'))},
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)


def preflight(out, progress):
    write_json(out/'protocol.json', dict(PROTOCOL,fixed_at=now(),labels_not_used_for_any_selection=True))
    env = environment();write_json(out/'environment.json',env)
    cfg,contract,ref,training = training_identity(out)
    write_json(out/'acceptance/training_audit.json',training)
    write_json(out/'experiment_contract.json',contract)
    source=PairedWindowSource('THEIA_E5')
    data,test_nodes=audit_data(source,contract,progress)
    write_json(out/'acceptance/data_audit.json',data)
    # Label audit is isolated: it cannot feed config, calibration, selection or threshold functions.
    labels=audit_labels(source.manifest_path.parent,test_nodes)
    write_json(out/'acceptance/label_audit.json',labels)
    del test_nodes; gc.collect()
    nodes=source.nodes()
    # Real checkpoint load + original complete first microbatch, no TEST.
    from data_utils import load_training_checkpoint
    model=pe.build(source,cfg,torch.device('cuda:0'),nodes)
    load_training_checkpoint(model,ref['path'],restore_rng=False,map_location='cpu')
    model.reset_state();before=parameter_digests(model)
    row=next(pe.score_batches(model,source,cfg,'train',MappedHistory(source,cfg),torch.device('cuda:0')))
    require(len(row)==512 and all(math.isfinite(r['loss_type']) for r in row), 'real GPU smoke failed')
    require(before==parameter_digests(model), 'smoke mutated model weights')
    write_json(out/'acceptance/smoke.json',dict(status='PASS',events=512,checkpoint=ref,
        physical_gpu_id=1,parameters_unchanged=True,split='train',precision='float32'))
    del model,row;gc.collect();torch.cuda.empty_cache()
    instrument(source,cfg,out,progress)
    progress.update(stage='FREEZE_NORMAL_VAL_PROFILE')
    profile=pe.freeze_profile(source,cfg,torch.device('cuda:0'),nodes,ref,out/'frozen/B',['B'])
    progress.update(stage='VAL_LOO_EXPORT_AND_THRESHOLD_AUDIT')
    with open(profile['calibrator'],'rb') as f:cal=pickle.load(f)
    agg=pe.TopNodes();scores=[];writer=None
    with (out/'validation_events.csv').open('x',newline='') as f:
        for i,r in enumerate(cal.iter_combined(cal.reference,validation=True),1):
            value=r['score_type_calibrated'];require(math.isfinite(value),'nonfinite VAL calibrated score')
            agg.add(r['srcnode'],r['dstnode'],value);scores.append(value)
            if writer is None:writer=csv.DictWriter(f,fieldnames=list(r));writer.writeheader()
            writer.writerow(r)
            if i%250000==0:progress.update(stage='VAL_LOO_EXPORT_AND_THRESHOLD_AUDIT',events=i)
    require(len(scores)==data['inventory']['val']['events'],'VAL coverage')
    node_scores=agg.scores();threshold=float(np.quantile(list(node_scores.values()),.999))
    require(threshold==profile['thresholds']['B'],'independent VAL threshold mismatch')
    with (out/'validation_nodes.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['node_id','score']);w.writerows(sorted(node_scores.items()))
    frozen=dict(stage='FROZEN_EVALUATION',frozen_at=now(),source_identity=source.identity(),
        profiles={'B':profile},primary_b_checkpoint=ref,contract_sha256=sha256(RUN/'experiment_contract.json'),
        test_read=False,event_threshold=float(np.quantile(scores,.999)),event_threshold_source='normal VAL LOO event q=.999; auxiliary only',
        protocol_sha256=sha256(out/'protocol.json'),node_threshold=threshold)
    write_json(out/'frozen_evaluation.json',frozen)
    check_frozen(out,cfg,source,ref)
    write_json(out/'acceptance/freeze_audit.json',dict(status='PASS',normal_val_events=len(scores),
        normal_val_nodes=len(node_scores),node_threshold=threshold,calibrator_sha256=profile['calibrator_sha256'],
        test_events_opened_by_fitting_source=source.test_opened,test_labels_used_for_fit=False,
        independent_threshold_recomputed=True,protocol_sha256=frozen['protocol_sha256']))
    require(not source.test_opened, 'TEST fitting leakage')
    # The source holding normal-only dense storage is deliberately not reused for TEST.
    progress.update(status='PREFLIGHT_READY',stage='AWAITING_CODE_TEST_RECEIPT',checkpoint_sha256=EXPECTED_SHA)


def verify_inputs(out, full_hash=False):
    data=read(out/'acceptance/data_audit.json');labels=read(out/'acceptance/label_audit.json')
    records=data['windows']+[data['manifest'],data['statistics']]+labels['sources']
    for r in records:
        p=Path(r['path']);s=p.stat()
        require(s.st_size==r['bytes'] and s.st_mtime_ns==r['mtime_ns'],'input changed: '+str(p))
        if full_hash:require(sha256(p)==r['sha256'],'input SHA changed: '+str(p))
    return data,labels


def run_test(out,progress):
    acceptance=read(out/'acceptance/acceptance.json')
    require(acceptance['status']=='PASS' and acceptance['git']==git(),'prelaunch acceptance missing/stale')
    for rel,h in acceptance['sealed_artifacts'].items():
        require(sha256(out/rel)==h,'acceptance artifact changed: '+rel)
    require(not (out/'evaluation').exists(),'duplicate TEST output')
    env=environment();write_json(out/'startup_identity.json',dict(env,started_at=now(),checkpoint_sha256=EXPECTED_SHA))
    cfg,contract,ref,_=training_identity(out)
    data,labels=verify_inputs(out)
    source=PairedWindowSource('THEIA_E5')  # fresh instance: never reuse normal-only dense history
    frozen,profile=check_frozen(out,cfg,source,ref)
    require(sha256(out/'protocol.json')==frozen['protocol_sha256'],'protocol changed')
    source.open_test(frozen)
    require([str(p) for p in source.paths['test']]==[w['path'] for w in data['windows'] if w['split']=='test'],'TEST universe changed')
    write_json(out/'data_inventory.json',source.inventory())
    nodes=source.nodes();(out/'evaluation').mkdir()
    progress.update(stage='PREPARE_TRAIN_VAL_REPLAY',test_read=True)
    instrument(source,cfg,out,progress)
    pe.evaluate_profile(source,cfg,torch.device('cuda:0'),nodes,profile,out/'frozen/B',out/'evaluation')
    progress.update(stage='FINAL_COVERAGE_AND_METRICS_AUDIT')
    target=out/'evaluation/B';ys=[];pred=[];scores=[];observed=set();count=0
    labels_set=set(labels['labels']);event_threshold=frozen['event_threshold'];ag=pe.TopNodes()
    start=data['inventory']['train']['events']+data['inventory']['val']['events']
    with (target/'event_predictions.csv').open() as f,(target/'event_endpoint_proxy_predictions.csv').open('x',newline='') as g:
        w=csv.writer(g);w.writerow(['event_index','y_true_endpoint_proxy','y_hat_event_aux','score_calibrated'])
        for r in csv.DictReader(f):
            idx=int(r['event_index']);s=int(r['srcnode']);d=int(r['dstnode']);v=float(r['score_calibrated'])
            require(idx==start+count and math.isfinite(v),'event export coverage/order')
            require(v==float(r['score_type_calibrated']) and r['score_mode']=='type','not type-only')
            y=int(s in labels_set or d in labels_set);pr=int(v>event_threshold)
            ys.append(y);pred.append(pr);scores.append(v);w.writerow([idx,y,pr,v]);ag.add(s,d,v)
            count+=1;observed.update((s,d))
    require(count==data['inventory']['test']['events'],'incomplete TEST coverage')
    require(len(observed)==data['inventory']['test']['nodes'],'incomplete TEST node universe')
    rr=list(csv.DictReader((target/'node_predictions.csv').open()))
    require({int(r['node_id']) for r in rr}==observed,'node export coverage')
    ns=ag.scores();threshold=profile['thresholds']['B']
    for r in rr:
        nid=int(r['node_id']);require(float(r['score'])==ns[nid] and int(r['y_hat'])==int(ns[nid]>threshold), 'node score/threshold mismatch')
        require(int(r['y_true'])==int(nid in labels_set),'node label mismatch')
    nm=read(target/'metrics.json');independent=pe.node_metrics([dict(node_id=int(r['node_id']),score=float(r['score']),y_hat=int(r['y_hat']),y_true=int(r['y_true'])) for r in rr])
    require(all(nm[k]==v for k,v in independent.items()),'node metric export mismatch')
    nm.update(confusion_matrix=[[nm['tn'],nm['fp']],[nm['fn'],nm['tp']]],
        confusion_matrix_order='rows=true[0,1], columns=predicted[0,1]',official_level='node',
        label_policy=PROTOCOL['labels']);write_json(target/'metrics.json',nm)
    em=pe.finite_json(compute_classification_metrics(ys,pred,scores))
    em.update(events=count,positives=sum(ys),threshold=event_threshold,official_event_ground_truth=False,label_policy=PROTOCOL['event_labels'])
    write_json(target/'event_endpoint_proxy_metrics.json',em)
    write_json(out/'coverage.json',dict(status='PASS',expected_test_events=count,scored_test_events=count,
        event_coverage=1.,node_coverage=1.,test_nodes=len(observed),ground_truth_total=len(labels_set),
        ground_truth_in_test=len(observed&labels_set),ground_truth_outside_test=sorted(labels_set-observed),
        invalid_scores=0,dropped_events=0,node_aggregation_recomputed=True,metrics_recomputed=True))
    check_source=PairedWindowSource('THEIA_E5');check_frozen(out,cfg,check_source,ref)
    verify_inputs(out,full_hash=True)
    require(sha256(ref['path'])==EXPECTED_SHA,'checkpoint mutated')
    progress.update(status='RUNNING',stage='EVALUATION_DONE_PENDING_WRAPPER_AUDIT',finished_scoring_at=now())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['preflight','run'],required=True)
    p.add_argument('--output',type=Path,default=OUTPUT)
    a=p.parse_args();out=a.output.resolve()
    require(out==OUTPUT,'formal output root is fixed')
    if a.mode=='preflight':
        out.mkdir(exist_ok=False);(out/'acceptance').mkdir()
    progress=Progress(out,a.mode)
    try:
        (preflight if a.mode=='preflight' else run_test)(out,progress)
    except BaseException as exc:
        progress.update(status='BLOCKED',stage='FAILED',error=repr(exc),finished_at=now())
        write_json(out/'failure.json',dict(status='BLOCKED',error=repr(exc),time=now(),mode=a.mode))
        raise


if __name__=='__main__':
    main()

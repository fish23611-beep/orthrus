#!/usr/bin/env python3
"""P5-19 staged A/B experiment. CPU dry-run never reads TEST or initializes CUDA."""
import argparse
import json
import os
from pathlib import Path
import platform
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import torch
from mstc.paired_data import PairedWindowSource, sha256
from mstc.paired_experiment import (config_for, paired_contract, train_model, write_json, now, git_commit)
from mstc.paired_evaluation import freeze_profile, evaluate_profile, verify_frozen


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=('THEIA_E3','THEIA_E5'),required=True)
    p.add_argument('--physical-gpu-id',type=int,choices=(0,1),required=True)
    p.add_argument('--seed',type=int,choices=(0,),default=0)
    p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--source-root',type=Path)
    p.add_argument('--epochs',type=int,default=6)
    p.add_argument('--mode',choices=('prepare','paired','A','B','evaluate'),default='paired')
    p.add_argument('--include-test',action='store_true')
    p.add_argument('--resume-run',type=Path,help='prior dataset/seed_0 directory; write only to a new output root')
    p.add_argument('--migration-receipt',type=Path,help='verified native migration receipt; requires --resume-run and Model B')
    p.add_argument('--expected-contract-sha256',help='prepared release contract digest; checked before training')
    p.add_argument('--frozen-run',type=Path,help='completed paired dataset/seed_0 directory for independent TEST')
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--max-events',type=int,default=256,help='dry-run events per normal split; maximum 1024')
    return p


def execution_device(args):
    if args.device == 'cuda':
        if os.environ.get('GPU_EXECUTION_AUTHORIZATION') != '1':
            raise PermissionError('GPU_EXECUTION_AUTHORIZATION: explicit P5-19 user authorization required')
        if os.environ.get('CUDA_VISIBLE_DEVICES') != str(args.physical_gpu_id):
            raise ValueError('physical GPU must be mapped exactly once; internal device is cuda:0')
    return torch.device('cuda:0' if args.device=='cuda' else 'cpu')


def run(args):
    if args.migration_receipt and (not args.resume_run or args.mode != 'B' or args.include_test):
        raise ValueError('migration receipt requires resume-run, B, and normal TRAIN/VAL only')
    if args.epochs < 1:
        raise ValueError('epochs must be positive')
    if args.dry_run:
        if args.device != 'cpu' or args.include_test or args.mode == 'evaluate' or not 1 <= args.max_events <= 1024:
            raise ValueError('dry-run requires CPU, bounded normal data, no TEST')
        args.epochs=1
    elif args.device == 'cpu' and args.mode != 'prepare':
        raise ValueError('use --dry-run for CPU verification')
    device=execution_device(args)
    if args.mode == 'evaluate':
        if not args.frozen_run or not args.include_test or args.resume_run:
            raise ValueError('independent evaluation requires --frozen-run and --include-test')
    elif args.frozen_run or (args.include_test and args.mode != 'paired'):
        raise ValueError('TEST requires completed paired A/B freeze')
    torch.set_num_threads(1)
    output=args.output_root.resolve()/args.dataset/'seed_0'
    output.mkdir(parents=True,exist_ok=False)
    status_data=dict(status='RUNNING',stage='PREPARE',dataset=args.dataset,seed=0,
                     physical_gpu_id=args.physical_gpu_id,internal_device='cuda:0' if args.device=='cuda' else 'cpu',
                     dry_run=args.dry_run,gpu_executed=False,test_read=False,pid=os.getpid(),
                     started_at=now(),git_commit=git_commit(),host=platform.node(),
                     cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
    def status(**values):
        status_data.update(values,updated_at=now());write_json(output/'status.json',status_data)
        with (output/'progress.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(status_data, ensure_ascii=False, allow_nan=False)+'\n')
        print(json.dumps(values,ensure_ascii=False),flush=True)
    status()
    try:
        source=PairedWindowSource(args.dataset,args.source_root,max_events=args.max_events if args.dry_run else None)
        write_json(output/'normal_inventory.json',source.inventory())
        write_json(output/'source_identity.json',source.identity())
        write_json(output/'historical_reference.json',dict(name='old no_time',
            artifact_root='/mnt/datadisk/yby/mstc/artifacts/p5_4_3_no_time_20261109_114842',
            status='historical reference, configuration not matched to A; metrics not read during preparation',
            test_status='EXPLORATORY_CONDITIONAL'))
        if device.type=='cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA unavailable')
            torch.cuda.set_device(device)
            _cuda_warmup = torch.empty((1,), device=device)
            del _cuda_warmup
            torch.cuda.reset_peak_memory_stats(device)
            status(gpu_executed=True)
        if args.mode=='prepare':
            cfg=config_for(args.dataset,output,'A',args.epochs,args.seed)
            sample=next(source.batches('train',cfg))
            nodes=torch.unique(torch.cat((sample.src,sample.dst)))
        else:
            nodes=source.nodes()
        contract=paired_contract(source,output,args.epochs,args.seed,device,nodes)
        if args.expected_contract_sha256:
            from mstc.native_migration import object_hash
            if object_hash(contract) != args.expected_contract_sha256:
                raise ValueError('prepared release contract changed before launch')
        write_json(output/'experiment_contract.json',contract)
        if args.mode=='prepare':
            for name,cfg in contract['resolved'].items():
                write_json(output/name/'config_resolved.json',cfg)
            status(status='PASS',stage='PREPARED_NOT_EXECUTED',finished_at=now())
            return status_data
        if args.resume_run:
            previous=json.loads((args.resume_run/'experiment_contract.json').read_text())
            if args.migration_receipt:
                from mstc.native_migration import verify_migration
                verify_migration(args.migration_receipt,args.resume_run,previous,contract)
                write_json(output/'migration_provenance.json',json.loads(args.migration_receipt.read_text()))
            elif contract != previous:
                raise ValueError('resume contract/data/code/budget changed; preserve original run')
        if args.mode=='evaluate':
            frozen=json.loads((args.frozen_run/'frozen_evaluation.json').read_text())
            original=json.loads((args.frozen_run/'experiment_contract.json').read_text())
            if contract != original:
                raise ValueError('frozen evaluation contract/data/code/budget changed')
            frozen_base=args.frozen_run/'frozen'
        else:
            manifests={}
            for name in ('A','B') if args.mode=='paired' else (args.mode,):
                if source.identity() != contract['source_identity']:
                    raise ValueError('normal source changed during paired training')
                cfg=config_for(args.dataset,output/name,name,args.epochs,args.seed)
                manifests[name]=train_model(source,output,name,cfg,device,nodes,contract,status,args.resume_run)
            if args.mode!='paired':
                status(status='PASS',stage='TRAIN_VAL_COMPLETE',finished_at=now());return status_data
            if source.identity() != contract['source_identity']:
                raise ValueError('normal source changed before freeze')
            status(stage='FREEZE_NORMAL_VAL')
            frozen_base=output/'frozen';profiles={}
            same_b = manifests['B']['selection']['primary'] == manifests['B']['selection']['val_type_ce']
            specifications = [
                ('A','A',manifests['A']['selection']['primary'],['A']),
                ('BCD','B',manifests['B']['selection']['primary'],
                 ['B','C','D','B_type_selected'] if same_b else ['B','C','D'])]
            if not same_b:
                specifications.append(('B_type_selected','B',manifests['B']['selection']['val_type_ce'],['B_type_selected']))
            for key,model,ref,names in specifications:
                cfg=config_for(args.dataset,output/model,model,args.epochs,args.seed)
                profiles[key]=freeze_profile(source,cfg,device,nodes,ref,frozen_base/key,names)
            frozen=dict(stage='FROZEN_EVALUATION',frozen_at=now(),source_identity=source.identity(),
                        contract_sha256=sha256(output/'experiment_contract.json'),profiles=profiles,
                        primary_bcd_checkpoint=profiles['BCD']['checkpoint'],
                        test_status='EXPLORATORY_CONDITIONAL',test_read=False)
            write_json(output/'frozen_evaluation.json',frozen)
        if args.include_test:
            # This is the only TEST discovery call. All model/score/threshold rules already persisted.
            if sha256((args.frozen_run or output)/'experiment_contract.json') != frozen['contract_sha256']:
                raise ValueError('frozen contract changed')
            verify_frozen(frozen,frozen_base,source.identity(),contract)
            status(stage='FROZEN_EVALUATION')
            source.open_test(frozen);status(test_read=True)
            nodes=source.nodes();evaluation=output/'evaluation';evaluation.mkdir()
            for key,profile in frozen['profiles'].items():
                model='A' if key=='A' else 'B'
                cfg=config_for(args.dataset,output/model,model,args.epochs,args.seed)
                status(stage='TEST',profile=key,checkpoint=profile['checkpoint'])
                evaluate_profile(source,cfg,device,nodes,profile,frozen_base/key,evaluation)
            write_json(evaluation/'test_source_inventory.json',dict(inventory=source.inventory(),
                files=[dict(h,bytes=Path(h['path']).stat().st_size,mtime_ns=Path(h['path']).stat().st_mtime_ns)
                       for h in source.headers if h['split']=='test']))
        if device.type=='cuda':
            status(peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device),
                   peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(device))
        status(status='PASS',stage='COMPLETE' if args.include_test else 'FROZEN_WAITING_EVALUATION',finished_at=now())
    except BaseException as exc:
        status(status='FAIL',error=f'{type(exc).__name__}: {exc}',finished_at=now())
        traceback.print_exc();raise
    return status_data


if __name__=='__main__':
    args=parser().parse_args()
    if os.environ.get('MSTC_NORMAL_ONLY_LABEL_FREE') == '1':
        if args.include_test or args.mode != 'B' or args.frozen_run:
            raise ValueError('label-free release permits normal-only Model B training')
        from unittest.mock import patch
        # Private label path is not part of sanitized training config. Never
        # discover labels for an explicitly normal-only TRAIN/VAL release.
        with patch('config._resolve_ground_truth_dir',
                   return_value=str(args.output_root/'unused_labels')+'/'):
            run(args)
    else:
        run(args)


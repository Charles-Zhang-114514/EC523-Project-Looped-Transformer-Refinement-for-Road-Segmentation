#!/usr/bin/env python3
"""Independent ZIP acceptance; serial CUDA children, CPU-only official scorers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
ROOT=Path(__file__).resolve().parents[1]
SOURCES={'tvs':('runs/refiner_r6/TVS_s1/checkpoints/epoch_002.pt','results/wave6/metrics.json','TVS_s1'),
         'cd':('runs/refiner_r5/CD_s0/checkpoints/best.pt','results/wave5/cd_bs/metrics.json','CD_s0')}


def read(path):return json.loads(Path(path).read_text())
def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def metadata(path):
    with Path(path).open('rb') as stream:
        size=struct.unpack('<Q',stream.read(8))[0]
        if size>4*1024**2:raise ValueError('Unexpected safetensors header size')
        return json.loads(stream.read(size)).get('__metadata__',{})


def precision_status(differences):
    if not differences or not all(math.isfinite(x) for x in differences):
        raise ValueError("Nonfinite or missing metric differences")
    maximum=max(abs(x) for x in differences)
    return 'pass' if maximum<=1e-5 else 'manual' if maximum<=1e-4 else 'fail'


def prepare_rows(work):
    split=read(ROOT/'configs/val_split_seed0.json')['Val-rep'];clean=[]
    data=Path(os.environ['EC523_DATA_DIR'])
    for domain,names in split.items():
        for name in sorted(names):
            image=data/'Val'/domain/'images_png'/name
            clean.append(dict(id=domain.lower()+'/'+Path(name).stem,domain=domain,image=str(image),
                              label=str(image.parent.parent/'masks_png'/name),cache_id=f'Val/{domain}/{Path(name).stem}'))
    stress_root=ROOT/'runs/stress/seed523';stress=read(stress_root/'manifest.json')
    if read(stress_root/'generation.json')['seed']!=523:raise ValueError('Wrong stress seed')
    lookup={r['id']:r for r in clean}
    if len(clean)!=835 or len(stress)!=835 or {r['id'] for r in stress}!=set(lookup):
        raise ValueError('Expected matching835-image clean/stress splits')
    stress_rows=[]
    for row in stress:
        image=Path(row['image']);image=image if image.is_absolute() else stress_root/image
        stress_rows.append(dict(lookup[row['id']],image=str(image),label=row['label']))
    parts={'clean':clean,'stress':stress_rows}
    for part,rows in parts.items():
        for row in rows:
            for key in ['image','label']:
                if not Path(row[key]).is_file():raise FileNotFoundError(row[key])
            target=work/'inputs'/part/(row['id']+'.png')
            target.parent.mkdir(parents=True,exist_ok=True);target.symlink_to(Path(row['image']).resolve())
    (work/'rows.json').write_text(json.dumps(parts));return parts


def initialize_metrics(starter):
    global METRICS
    sys.path.insert(0,starter)
    spec=importlib.util.spec_from_file_location('tta_acceptance_official_metrics',Path(starter)/'metrics.py')
    METRICS=importlib.util.module_from_spec(spec);sys.modules[spec.name]=METRICS;spec.loader.exec_module(METRICS)


def score_one(task):
    import numpy as np
    from PIL import Image
    row,out,reference,prefix=task
    with Image.open(Path(out)/'road_masks'/(row['id']+'.png')) as im:mask=np.array(im)
    probability=np.load(Path(out)/'probabilities'/(row['id']+'.npy'),allow_pickle=False)
    if (mask.shape!=(1024,1024) or mask.dtype!=np.uint8 or not set(np.unique(mask))<={0,1}
            or probability.shape!=mask.shape or probability.dtype!=np.float32
            or not np.isfinite(probability).all() or probability.min()<0 or probability.max()>1
            or not np.array_equal(mask,(probability>=.5).astype(np.uint8))):
        raise ValueError('PG2 invalid output '+row['id'])
    with Image.open(row['label']) as im:labels=np.array(im)
    with Image.open(Path(reference)/(row['id']+'.png')) as im:expected=np.array(im)
    flips=int(np.count_nonzero(mask!=expected))
    if prefix:
        a=np.load(Path(out)/'trace/k2'/(row['id']+'.npy'),allow_pickle=False)
        b=np.load(Path(prefix)/(row['id']+'.npy'),allow_pickle=False)
        if not np.array_equal(a,b):raise ValueError('PG3 prefix probabilities differ: '+row['id'])
    return row['domain'],asdict(METRICS.image_counts(mask.astype(np.float32),labels)),flips


def score_outputs(rows,out,reference,prefix,expected,k):
    initialize_metrics(os.environ['EC523_STARTER_DIR']);run=read(out/'run.json');ids={r['id'] for r in rows}
    if (run['steps']!=k or run['number_of_images']!=len(rows) or run.get('draft_tta')!='d4'
            or run['mode']!='two-phase' or not run['cache_removed']
            or {r['id'] for r in run['images']}!=ids or any(r['core_calls']!=k for r in run['images'])):
        raise ValueError('PG2 invalid run manifest/core counts')
    for folder,suffix in [('road_masks','.png'),('probabilities','.npy')]:
        actual={p.relative_to(out/folder).with_suffix('').as_posix() for p in (out/folder).rglob('*'+suffix)}
        if actual!=ids:raise ValueError('PG2 output ID/count mismatch')
    counts={d:METRICS.Counts() for d in ['Urban','Rural']};flips={d:0 for d in ['Urban','Rural']}
    tasks=((r,str(out),str(reference),str(prefix) if prefix else None) for r in rows)
    with ProcessPoolExecutor(max_workers=6,mp_context=mp.get_context('spawn'),initializer=initialize_metrics,
                             initargs=(os.environ['EC523_STARTER_DIR'],)) as pool:
        for domain,values,n in pool.map(score_one,tasks,chunksize=1):
            counts[domain]+=METRICS.Counts(**values);flips[domain]+=n
    counts['Overall']=counts['Urban']+counts['Rural'];flips['Overall']=flips['Urban']+flips['Rural']
    comparisons=[];groups={}
    for domain,value in counts.items():
        actual=METRICS.summarize(value);groups[domain]=dict(scores=actual,counts=asdict(value))
        for key in ['road_iou','cldice','boundary_iou','quality']:
            comparisons.append(dict(domain=domain,K=k,metric=key,actual=actual[key],
                                    expected=expected[domain][str(k)][key],difference=actual[key]-expected[domain][str(k)][key]))
    return dict(groups=groups,comparisons=comparisons,pixel_flips_against_repository=flips,
                PG2=True,PG3=True if prefix else None,core_count_checks=len(rows),run=run)


def reference_masks(args):
    # Only this child initializes CUDA; its supervisor does not import torch.
    sys.path[:0]=[str(ROOT),str(ROOT/'src')]
    import numpy as np
    from PIL import Image
    import torch
    from analysis import evaluate_draft_tta as tta
    from scripts import train_refiner as runner
    from scripts.eval_stress import load_model
    from looproad.data.draft_cache import DraftCache
    if not torch.cuda.is_available():raise RuntimeError('Reference acceptance requires a GPU node')
    torch.manual_seed(0);torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    device=torch.device('cuda');headpath=ROOT/'runs/draft_head/A1-i/best.pt'
    encoder,head,_=runner.y0.load_frozen_probe(headpath,device)
    model,_=load_model(ROOT/SOURCES[args.pkg][0],device,digest(ROOT/'configs/val_split_seed0.json'))
    cache=DraftCache(ROOT/'runs/cache/tta_draft_a1i_s0',headpath,ROOT/'configs/val_split_seed0.json')
    with torch.no_grad():
        for part,rows in read(args.work/'rows.json').items():
            for row in rows:
                with Image.open(row['image']) as im:x=np.array(im,dtype=np.uint8)
                x=torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1),dtype=np.float32)/255.).unsqueeze(0).to(device)
                raw=encoder(x);features=head.refiner_features(raw) if hasattr(head,'refiner_features') else raw
                draft=(cache.load([row['cache_id']],device) if part=='clean' else
                       tta.average_d4_logits(lambda view:head(encoder(view)),x,head(raw)))
                for key,answer,_,_ in runner.inference_steps(model,features,draft,[1,2,4,8] if part=='clean' else [4],device):
                    path=args.work/'reference'/part/('k'+str(key))/(row['id']+'.png')
                    path.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(tta.binary_mask(answer)).save(path)
    print('REFERENCE_MASKS_COMPLETE',flush=True)


def execute(cmd,cwd,env,log):
    with Path(log).open('w') as stream:
        result=subprocess.run(cmd,cwd=cwd,env=env,stdout=stream,stderr=subprocess.STDOUT,check=False)
    if result.returncode:raise RuntimeError(f'Child exit {result.returncode}; inspect {Path(log).name}')


def acceptance(args):
    args.reports.mkdir(parents=True,exist_ok=False)
    work=Path(tempfile.mkdtemp(prefix='submission-tta-',dir=args.scratch))
    try:
        if shutil.disk_usage(work).free<64*1024**3:raise OSError('Need64 GiB free node-local scratch')
        parts=prepare_rows(work);package=ROOT/'runs/submission_packages'/f'{"tvs_s1" if args.pkg=="tvs" else "cd_s0"}_tta.zip'
        import zipfile
        unpack=work/'unpacked'
        with zipfile.ZipFile(package) as z:
            for item in z.infolist():
                if Path(item.filename).is_absolute() or '..'in Path(item.filename).parts or not stat.S_ISREG(item.external_attr>>16):
                    raise ValueError('Unsafe package member')
                if item.filename.startswith('submission/encoder/') and not item.filename.endswith('LICENSE.md'):
                    raise ValueError('Encoder must not be distributed in small ZIP')
            z.extractall(unpack)
        for name,source in [('model.safetensors',SOURCES[args.pkg][0]),('baseline.safetensors','runs/draft_head/A1-i/best.pt')]:
            meta=metadata(unpack/'submission'/name)
            if meta['source_sha256']!=digest(ROOT/source) or meta.get('draft_tta')!='d4':raise ValueError('Wrong exported source or TTA')
        env=dict(os.environ);env.pop('PYTHONPATH',None);env['PYTHONNOUSERSITE']='1'
        empty=work/'empty_hf';empty.mkdir()
        env.update(HF_HOME=str(empty),HF_HUB_CACHE=str(empty/'hub'),HUGGINGFACE_HUB_CACHE=str(empty/'hub'),
                   HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
        env.pop('TRANSFORMERS_CACHE',None)
        source=Path(os.environ.get('EC523_ENCODER_DIR',str(ROOT/'submission/encoder')))
        cmd=[sys.executable,'submission/fetch_encoder.py']
        if source.is_dir():cmd+=['--from-dir',str(source)]
        else:
            url=os.environ.get('ENCODER_ZIP_URL')
            if not url:
                found=re.search(r'https://drive[.]usercontent[.]google[.]com/[^\s<>]+',(unpack/'submission/README.md').read_text())
                url=found[0].rstrip(chr(96)) if found else None
            if not url:raise ValueError('Set EC523_ENCODER_DIR to the offline encoder directory from README')
            cmd+=['--from-url',url]
        execute(cmd+['--dest','submission/encoder'],unpack,env,args.reports/'encoder_prepare.log')
        execute([sys.executable,str(Path(__file__).resolve()),'--reference','--pkg',args.pkg,'--work',str(work)],ROOT,dict(os.environ),args.reports/'repository_reference.log')
        archive=read(ROOT/SOURCES[args.pkg][1])['runs'][SOURCES[args.pkg][2]]
        report=dict(package=args.pkg,zip_sha256=digest(package),reference_scope='pixel flips compare against fresh repository inference; archived masks are unavailable',runs={})
        for part,ks in [('clean',[1,2,4,8]),('stress',[4])]:
            for k in ks:
                out=work/f'{part}_out_k{k}'
                cmd=[sys.executable,'-u','submission/predict.py','--checkpoint','submission/model.safetensors',
                     '--baseline','submission/baseline.safetensors','--encoder-dir','submission/encoder',
                     '--input',str(work/'inputs'/part),'--output',str(out),'--steps',str(k),'--device','cuda',
                     '--cache-dir',str(work/'cache'),'--seed','0']
                if part=='clean' and k==4:cmd+=['--save-trace']
                label=f'{part}_k{k}';execute(cmd,unpack,env,args.reports/(label+'.log'))
                if any(p.is_file() for p in empty.rglob('*')):raise ValueError('Independent package populated the empty HF cache')
                shutil.copyfile(out/'run.json',args.reports/(label+'_run.json'))
                expected=archive['evaluation_groups' if part=='clean' else 'stress_groups']
                row=score_outputs(parts[part],out,work/'reference'/part/f'k{k}',work/'prefix2' if part=='clean' and k==4 else None,expected,k)
                report['runs'][label]=row
                if part=='clean' and k==2:shutil.copytree(out/'probabilities',work/'prefix2')
                shutil.rmtree(out)
                if part=='clean' and k==4:shutil.rmtree(work/'prefix2')
                (args.reports/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        comparisons=[c for row in report['runs'].values() for c in row['comparisons']]
        if len(comparisons)!=60:raise ValueError('PG1 expects60 archived metric comparisons')
        pg1=precision_status([c['difference'] for c in comparisons])
        report.update(PG1=pg1,PG2=True,PG3=True,maximum_metric_difference=max(abs(c['difference']) for c in comparisons),
                      bf16_encoder=True,precision_note='Manual band requires human attribution; bf16 activity alone does not establish causality.')
        (args.reports/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print('SUBMISSION_TTA_ACCEPTANCE_'+('COMPLETE' if pg1=='pass' else 'MANUAL' if pg1=='manual' else 'FAILED'),flush=True)
        print(json.dumps({k:report[k] for k in ['PG1','PG2','PG3','maximum_metric_difference']}),flush=True)
        return 0 if pg1=='pass' else 2 if pg1=='manual' else 1
    except Exception as error:
        (args.reports/'failure.json').write_text(json.dumps(dict(status='failed',error=str(error)),indent=2)+'\n')
        print('SUBMISSION_TTA_ACCEPTANCE_FAILED',flush=True)
        raise
    finally:shutil.rmtree(work)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pkg',choices=['tvs','cd'],required=True);p.add_argument('--scratch',type=Path);p.add_argument('--reports',type=Path)
    p.add_argument('--reference',action='store_true');p.add_argument('--work',type=Path);a=p.parse_args()
    if a.reference:reference_masks(a);return
    if a.scratch is None or a.reports is None:p.error('Supply scratch and reports')
    a.scratch=a.scratch.resolve();a.reports=a.reports.resolve()
    if a.scratch.is_relative_to(ROOT) or not a.reports.is_relative_to(ROOT/'runs'):
        p.error('Scratch must be outside repository and reports under runs')
    raise SystemExit(acceptance(a))


if __name__=='__main__':main()

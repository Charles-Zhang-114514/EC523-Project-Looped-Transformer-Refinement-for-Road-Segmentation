#!/usr/bin/env python3
"""GPU-only qualitative panels; workers use official CPU metrics, never CUDA."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
STAGES=(0,1,2,4,8)
OFFICIAL=None


def metric_init(starter):
    global OFFICIAL
    sys.path.insert(0,starter)
    spec=importlib.util.spec_from_file_location('figures_official_metrics',Path(starter)/'metrics.py')
    OFFICIAL=importlib.util.module_from_spec(spec);sys.modules[spec.name]=OFFICIAL;spec.loader.exec_module(OFFICIAL)


def image_scores(task):
    import numpy as np
    from PIL import Image
    label,packed=task
    with Image.open(label) as im:gt=np.array(im)
    result={}
    for k in STAGES:
        mask=np.unpackbits(packed[k],count=gt.size).reshape(gt.shape).astype(np.float32)
        result[k]=OFFICIAL.summarize(OFFICIAL.image_counts(mask,gt))['quality']
    return result


def overlay(current,previous):
    import numpy as np
    out=np.zeros((*current.shape,3),dtype=np.uint8)
    out[current & previous]=(255,255,255)
    out[current & ~previous]=(230,95,0)
    out[previous & ~current]=(0,145,215)
    return out


def gt_comparison(prediction,gt):
    """TP/FP use audit colors; magenta FN avoids change-overlay blue; ignore stays dark gray."""
    import numpy as np
    valid=gt!=0;truth=gt==3
    out=np.zeros((*gt.shape,3),dtype=np.uint8)
    out[prediction & truth & valid]=(0,255,0)
    out[prediction & ~truth & valid]=(255,0,0)
    out[~prediction & truth & valid]=(255,0,255)
    out[~valid]=(96,96,96)
    return out


def extremes(scored,domain):
    ordered=sorted((r for r in scored if r['domain']==domain),key=lambda r:(r['delta'],r['id']))
    return {r['id'] for r in ordered[:2]+ordered[-2:]}


def render(row,packed,selection,path,audit=False):
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    with Image.open(row['image']) as im:rgb=np.array(im.convert('RGB'))
    with Image.open(row['label']) as im:gt=np.array(im)
    def mask(k):return np.unpackbits(packed[k],count=gt.size).reshape(gt.shape).astype(bool)
    gt_rgb=np.zeros((*gt.shape,3),dtype=np.uint8);gt_rgb[gt==3]=255;gt_rgb[gt==0]=96
    draft=np.repeat((mask(0).astype(np.uint8)*255)[...,None],3,axis=2)
    arrays=[rgb,gt_rgb,draft]+[overlay(mask(k),mask(k-1)) for k in STAGES[1:]]+[gt_comparison(mask(8),gt)]
    titles=['RGB','GT (ignore=#606060)','y0: D4 TTA']+[f'K={k}; change vs K={k-1}' for k in STAGES[1:]]+['K=8 vs GT']
    w,h=gt.shape[1],gt.shape[0];canvas=Image.new('RGB',(len(arrays)*w,h+240),'white');draw=ImageDraw.Draw(canvas)
    try:font=ImageFont.truetype('DejaVuSans.ttf',30)
    except OSError:font=ImageFont.load_default(size=30)
    for i,(array,title) in enumerate(zip(arrays,titles)):
        canvas.paste(Image.fromarray(array),(i*w,64));draw.text((i*w+12,16),title,fill='black',font=font)
    caption=f"{row['id']} | {selection} | TVS s1, fixed epoch2 | orange=added; blue=removed; white (#FFFFFF)=retained road"
    draw.text((12,h+80),caption,fill='black',font=font)
    text='Changes are relative to the immediately previous iteration, including K3 and K7; colors do not indicate correctness.'
    if audit:text='Audit #21: GT does not label the audited road (single-reviewer e0 judgment); these panels use TVS, not e0.'
    draw.text((12,h+125),text,fill='black',font=font)
    draw.text((12,h+170),'Last panel compares K=8 with GT: green=TP; red=FP; magenta=FN; dark gray (#606060)=ignore in GT panels.',fill='black',font=font)
    canvas.save(path,dpi=(300,300))


def self_check():
    import numpy as np
    before=np.array([[0,1],[1,0]],dtype=bool);after=np.array([[1,1],[0,0]],dtype=bool)
    color=overlay(after,before)
    assert (color[0,0]==[230,95,0]).all() and (color[1,0]==[0,145,215]).all()
    assert (color[0,1]==[255,255,255]).all() and (color[1,1]==0).all()
    gt=np.array([[3,1,3],[1,0,0]],dtype=np.uint8)
    prediction=np.array([[1,1,0],[0,1,0]],dtype=bool)
    expected=np.array([[[0,255,0],[255,0,0],[255,0,255]],[[0,0,0],[96,96,96],[96,96,96]]],dtype=np.uint8)
    assert np.array_equal(gt_comparison(prediction,gt),expected)
    rows=[dict(domain='Urban',id=str(i),delta=i) for i in range(5)]
    assert extremes(rows,'Urban')=={'0','1','3','4'}
    assert 'torch' not in sys.modules
    print('MASK_HELPERS_SELF_CHECK_PASS (no torch import, no CUDA)')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--self-check',action='store_true')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.self_check:self_check();return
    if args.out is None:parser.error('--out is required for GPU rendering')
    out=args.out.resolve()
    if not out.is_relative_to(ROOT/'runs/figures/masks'):parser.error('Output must be under runs/figures/masks')
    if out.exists():raise FileExistsError('Use a fresh output directory')
    import numpy as np
    import torch
    from PIL import Image
    from scripts import train_refiner as runner, eval_stress
    from analysis.evaluate_draft_tta import average_d4_logits, binary_mask
    if not torch.cuda.is_available():raise RuntimeError('Real-image masks require a GPU job; CPU inference is forbidden')
    device=torch.device('cuda');torch.set_num_threads(1);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    split_path=ROOT/'configs/val_split_seed0.json';split=json.loads(split_path.read_text())['Val-rep']
    dataset=Path(os.environ['EC523_DATA_DIR']);all_rows=[]
    for domain in ['Urban','Rural']:
        for name in sorted(split[domain]):
            all_rows.append(dict(id=domain.lower()+'/'+Path(name).stem,domain=domain,image=str(dataset/'Val'/domain/'images_png'/name),
                                 label=str(dataset/'Val'/domain/'masks_png'/name)))
    assert len(all_rows)==835 and len({r['id'] for r in all_rows})==835
    rng=np.random.default_rng(0);random_ids=set()
    for domain in ['Urban','Rural']:
        eligible=[r['id'] for r in all_rows if r['domain']==domain]
        random_ids.update(rng.choice(eligible,1 if args.smoke else 4,replace=False).tolist())
    with (ROOT/'runs/manual_audit/key.csv').open() as f:
        audit=next(r['id'] for r in csv.DictReader(f) if r['audit_no']=='21')
    assert audit in {r['id'] for r in all_rows}
    selected=sorted(random_ids|({audit} if not args.smoke else set()))
    rows=[r for r in all_rows if r['id'] in random_ids] if args.smoke else all_rows
    for row in rows:
        assert Path(row['image']).is_file() and Path(row['label']).is_file()
    out.mkdir(parents=True)
    checkpoint=ROOT/'runs/refiner_r6/TVS_s1/checkpoints/epoch_002.pt'
    def digest(p):
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    encoder,head,_=runner.y0.load_frozen_probe(ROOT/'runs/draft_head/A1-i/best.pt',device)
    model,epoch=eval_stress.load_model(checkpoint,device,digest(split_path));assert epoch==2
    core_calls=[0]
    def hook(*_):core_calls[0]+=1
    handle=model.core.register_forward_hook(hook)
    retained={};scored=[];pending=deque();core_checks=0;peak_bytes=0;start=time.perf_counter()
    # Workers re-import this module without entering main; only the parent initializes CUDA.
    with ProcessPoolExecutor(max_workers=6,mp_context=mp.get_context('spawn'),initializer=metric_init,
                             initargs=(os.environ['EC523_STARTER_DIR'],)) as pool:
        def consume(task):
            row,packed,future=task;values=future.result();row=dict(row,A=values,delta=values[8]-values[0]);scored.append(row)
            candidates=set(selected)
            if not args.smoke:
                for domain in ['Urban','Rural']:candidates|=extremes(scored,domain)
            if row['id'] in candidates:retained[row['id']]=packed
            for key in list(retained):
                if key not in candidates:del retained[key]
            print(f"SCORED {row['id']} A0={values[0]:.6f} A8={values[8]:.6f}",flush=True)
        with torch.no_grad():
            for row in rows:
                with Image.open(row['image']) as im:rgb=np.array(im.convert('RGB'),dtype=np.uint8)
                x=torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1),dtype=np.float32)/255.).unsqueeze(0).to(device)
                raw=encoder(x);features=head.refiner_features(raw) if hasattr(head,'refiner_features') else raw
                draft=average_d4_logits(lambda view:head(encoder(view)),x,head(raw))
                assert torch.isfinite(draft).all()
                peak_bytes=max(peak_bytes,torch.cuda.max_memory_allocated(device))
                packed={0:np.packbits(binary_mask(draft).reshape(-1))};core_calls[0]=0
                for k,answer,_,_ in runner.inference_steps(model,features,draft,list(range(1,9)),device):
                    assert torch.isfinite(answer).all() and core_calls[0]==int(k)
                    core_checks+=1;peak_bytes=max(peak_bytes,torch.cuda.max_memory_allocated(device));packed[int(k)]=np.packbits(binary_mask(answer).reshape(-1))
                pending.append((row,packed,pool.submit(image_scores,(row['label'],packed))))
                if len(pending)>=12:consume(pending.popleft())
            while pending:consume(pending.popleft())
    handle.remove()
    lookup={r['id']:r for r in scored};panels=[]
    for image_id in sorted(random_ids):panels.append((image_id,'random_seed0_unselected'))
    if not args.smoke:
        for domain in ['Urban','Rural']:
            order=sorted((r for r in scored if r['domain']==domain),key=lambda r:(r['delta'],r['id']))
            for r in order[:2]:panels.append((r['id'],'selected_smallest_delta_A8_y0'))
            for r in order[-2:]:panels.append((r['id'],'selected_largest_delta_A8_y0'))
        panels.append((audit,'audit21_GT_omits_road'))
    index=[]
    for image_id,selection in panels:
        row=lookup[image_id];name=selection+'_'+image_id.replace('/','_')+'.png'
        render(row,retained[image_id],selection,out/name,audit=selection.startswith('audit21'))
        index.append(dict(filename=name,id=image_id,domain=row['domain'],selection=selection,
                          **{f'A_K{k}':row['A'][k] for k in STAGES}))
    with (out/'index.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(index[0]),lineterminator='\n');w.writeheader();w.writerows(index)
    report=dict(smoke=args.smoke,scored_images=len(scored),panels=len(index),random_ids=sorted(random_ids),
                audit21_id=audit,checkpoint_sha256=digest(checkpoint),split_sha256=digest(split_path),
                core_count_checks=core_checks,expected_core_count_checks=8*len(rows),
                seconds=time.perf_counter()-start,peak_cuda_bytes=peak_bytes,
                official_metric_path='EC523_STARTER_DIR/metrics.py (image_counts then summarize)',
                selection='random: default_rng(0), Urban then Rural sorted names; extremes: per-domain image A8-A0, ID tie-break',
                training_note='TVS trained on Train+Val-sel; seed chosen on Val-rep; selected examples are descriptive and optimistic')
    (out/'run.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'README.md').write_text('# Observed TVS qualitative panels\n\nRGB | GT | TTA y0 | K1 | K2 | K4 | K8 | K8 vs GT.\n'
      'Orange=added, blue=removed, white=retained road relative to K-1 (including K3 and K7). These change colors are not correctness labels.\n'
      'The last panel compares K8 with GT: green=TP; red=FP; magenta=FN. GT-panel ignore regions are dark gray (#606060); retained roads are pure white (#FFFFFF).\n'
      'Random examples use default_rng(0), four per domain in full mode; extremes are explicitly selected by per-image official A8-A0.\n'
      'Audit21 refers to the e0 reviewer case; panels show the final TVS model. The missing-GT statement is a reviewer judgment.\n'
      'Source: configs/val_split_seed0.json; runs/manual_audit/key.csv; A1-i best.pt; TVS_s1 epoch_002.pt; official image_counts/summarize.\n'
      'TVS includes Val-sel training and Val-rep seed selection; these panels are descriptive, not an independent selection result.\n')
    print('FIGURES_MASKS_SMOKE_COMPLETE' if args.smoke else 'FIGURES_MASKS_COMPLETE',flush=True)
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()

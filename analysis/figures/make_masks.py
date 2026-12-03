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
import math
from contextlib import nullcontext
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
STAGES=(0,1,2,4,8)
OFFICIAL=None
BEST_RULE='selected_gt_ge_1pct_smallest_delta_err'
WORST_RULE='selected_gt_ge_1pct_largest_delta_err'
MONOTONIC_RULE='selected_gt_ge_1pct_strict_A1_A2_A4_A8_max_A8_minus_A1'
RULE_TEXT={BEST_RULE:'GT road/valid >=1%; two smallest delta_err=(FP+FN)8-(FP+FN)0 per domain',
           WORST_RULE:'GT road/valid >=1%; two largest delta_err=(FP+FN)8-(FP+FN)0 per domain',
           MONOTONIC_RULE:'GT road/valid >=1%; strict A1<A2<A4<A8; maximum A8-A1 per domain',
           'random_seed0_unselected':'Fixed default_rng(0) random sample; no GT-fraction filter',
           'audit21_GT_omits_road':'Fixed audit_no21 from key.csv; no GT-fraction filter'}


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
    valid_pixels=int(np.count_nonzero(gt!=0));road_pixels=int(np.count_nonzero(gt==3))
    quality={};fp={};fn={}
    for k in STAGES:
        mask=np.unpackbits(packed[k],count=gt.size).reshape(gt.shape).astype(np.float32)
        counts=OFFICIAL.image_counts(mask,gt)
        quality[k]=OFFICIAL.summarize(counts)['quality']
        # Official union/intersection already exclude ignored pixels.
        fp[k]=int(counts.union)-road_pixels;fn[k]=road_pixels-int(counts.intersection)
        assert fp[k]>=0 and fn[k]>=0
    return dict(A=quality,FP=fp,FN=fn,valid_pixels=valid_pixels,gt_road_pixels=road_pixels,
                gt_road_fraction=road_pixels/valid_pixels if valid_pixels else 0.,
                delta_err=fp[8]+fn[8]-fp[0]-fn[0])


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


def is_eligible(row):
    # Integer comparison includes exactly1% without rounding ambiguity.
    return row['valid_pixels']>0 and 100*row['gt_road_pixels']>=row['valid_pixels']


def monotonic(row):
    return all(row['A'][a]<row['A'][b] for a,b in [(1,2),(2,4),(4,8)])


def chosen_cases(scored,domain):
    rows=[r for r in scored if r['domain']==domain and is_eligible(r)]
    best=sorted(rows,key=lambda r:(r['delta_err'],r['id']))[:2]
    worst=sorted(rows,key=lambda r:(-r['delta_err'],r['id']))[:2]
    rising=sorted((r for r in rows if monotonic(r)),key=lambda r:(-(r['A'][8]-r['A'][1]),r['id']))
    return [(r,BEST_RULE) for r in best]+[(r,WORST_RULE) for r in worst]+[(r,MONOTONIC_RULE) for r in rising[:1]]


SCORE_FIELDS=('id','domain','gt_road_fraction','gt_road_pixels','valid_pixels',
              *(f'A_K{k}' for k in STAGES),*(f'FP_K{k}' for k in STAGES),*(f'FN_K{k}' for k in STAGES),'delta_err')


def file_digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def score_record(row):
    return dict(id=row['id'],domain=row['domain'],gt_road_fraction=row['gt_road_fraction'],
                gt_road_pixels=row['gt_road_pixels'],valid_pixels=row['valid_pixels'],
                **{f'A_K{k}':row['A'][k] for k in STAGES},
                **{f'FP_K{k}':row['FP'][k] for k in STAGES},**{f'FN_K{k}':row['FN'][k] for k in STAGES},delta_err=row['delta_err'])


def validate_score_rows(scored):
    ids=[r['id'] for r in scored]
    if not ids or len(ids)!=len(set(ids)):raise ValueError('Scores require nonempty unique image IDs')
    for row in scored:
        if row['domain'] not in ('Urban','Rural') or row['id'].split('/')[0]!=row['domain'].lower():
            raise ValueError('Score ID/domain mismatch')
        valid=row['valid_pixels'];roads=row['gt_road_pixels']
        fraction=roads/valid if valid else 0.
        if not 0<=roads<=valid or not math.isfinite(row['gt_road_fraction']) or abs(row['gt_road_fraction']-fraction)>1e-12:
            raise ValueError('Invalid GT coverage or pixel counts')
        for k in STAGES:
            if not math.isfinite(row['A'][k]) or not 0<=row['A'][k]<=1:raise ValueError('Invalid saved A')
            if not 0<=row['FP'][k]<=valid-roads or not 0<=row['FN'][k]<=roads:raise ValueError('Invalid saved FP/FN')
        if row['delta_err']!=row['FP'][8]+row['FN'][8]-row['FP'][0]-row['FN'][0]:raise ValueError('Inconsistent delta_err')


def write_scores(path,scored):
    """Atomic durable export, also used to copy a validated recovery bundle."""
    validate_score_rows(scored);path=Path(path);temporary=path.with_suffix('.csv.tmp')
    with temporary.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,SCORE_FIELDS,lineterminator='\n');writer.writeheader()
        writer.writerows(score_record(row) for row in scored);stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)


def read_scores(path):
    with Path(path).open(newline='') as stream:
        reader=csv.DictReader(stream)
        if not set(SCORE_FIELDS).issubset(reader.fieldnames or []):raise ValueError('Missing score columns')
        scored=[dict(id=r['id'],domain=r['domain'],gt_road_fraction=float(r['gt_road_fraction']),
                     gt_road_pixels=int(r['gt_road_pixels']),valid_pixels=int(r['valid_pixels']),
                     A={k:float(r[f'A_K{k}']) for k in STAGES},FP={k:int(r[f'FP_K{k}']) for k in STAGES},
                     FN={k:int(r[f'FN_K{k}']) for k in STAGES},delta_err=int(r['delta_err'])) for r in reader]
    validate_score_rows(scored);return scored


def summarize_selection(scored):
    """CPU-only summary; shares the exact selector used by rendering."""
    summary={}
    for domain in ['Urban','Rural']:
        domain_rows=[r for r in scored if r['domain']==domain]
        summary[domain]=dict(scored=len(domain_rows),eligible=sum(is_eligible(r) for r in domain_rows),
            strictly_rising=sum(is_eligible(r) and monotonic(r) for r in domain_rows),
            selected=[dict(id=r['id'],rule=rule,delta_err=r['delta_err'],A8_minus_A1=r['A'][8]-r['A'][1])
                      for r,rule in chosen_cases(scored,domain)])
    return summary


def select_panels(scored,random_ids,audit_id,smoke):
    """Build the complete panel plan before any rendering, without CUDA."""
    ids={r['id'] for r in scored};fixed=set(random_ids)|({audit_id} if not smoke else set())
    if not fixed<=ids:raise ValueError('Scores lack fixed random/audit IDs')
    panels=[(image_id,'random_seed0_unselected') for image_id in sorted(random_ids)]
    for domain in ['Urban','Rural']:panels.extend((r['id'],rule) for r,rule in chosen_cases(scored,domain))
    if not smoke:panels.append((audit_id,'audit21_GT_omits_road'))
    return panels,summarize_selection(scored)


def read_score_bundle(path,expected_ids,provenance):
    path=Path(path);scored=read_scores(path)
    if {r['id'] for r in scored}!=set(expected_ids):raise ValueError('Scores do not match the requested split/smoke IDs')
    manifest=json.loads(path.with_suffix('.manifest.json').read_text())
    if not manifest.get('complete') or manifest.get('score_images')!=len(scored):raise ValueError('Incomplete scores bundle')
    if manifest.get('scoring_core_checks')!=8*len(scored):raise ValueError('Scores core-check count mismatch')
    if manifest.get('scores_sha256')!=file_digest(path):raise ValueError('Scores CSV SHA256 mismatch')
    for key,value in provenance.items():
        if manifest.get(key)!=value:raise ValueError('Scores provenance mismatch: '+key)
    return scored,manifest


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
    render_slides(row,packed,selection,path,audit)


def render_slides(row,packed,selection,report_path,audit=False):
    """Two presentation copies from the same masks, without another forward pass."""
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    with Image.open(row['image']) as im:rgb=np.array(im.convert('RGB'))
    with Image.open(row['label']) as im:gt=np.array(im)
    def mask(k):return np.unpackbits(packed[k],count=gt.size).reshape(gt.shape).astype(bool)
    gt_rgb=np.zeros((*gt.shape,3),dtype=np.uint8);gt_rgb[gt==3]=255;gt_rgb[gt==0]=96
    draft=np.repeat((mask(0).astype(np.uint8)*255)[...,None],3,axis=2)
    k1=overlay(mask(1),mask(0));k4=overlay(mask(4),mask(3));last=gt_comparison(mask(8),gt)
    layouts=[('row5',5,[rgb,draft,k1,k4,last],['RGB','y0: D4 TTA','K=1 vs K=0','K=4 vs K=3','K=8 vs GT']),
             ('grid2x3',3,[rgb,gt_rgb,draft,k1,k4,last],['RGB','GT (gray=ignore)','y0: D4 TTA','K=1 vs K=0','K=4 vs K=3','K=8 vs GT'])]
    directory=ROOT/'runs/figures/slides/masks'/report_path.parent.name;directory.mkdir(parents=True,exist_ok=True)
    def font(size):
        try:return ImageFont.truetype('DejaVuSans.ttf',size)
        except OSError:return ImageFont.load_default(size=size)
    title_font=font(64);caption_font=font(52);w,h=gt.shape[1],gt.shape[0];header=110
    for name,columns,arrays,titles in layouts:
        width=columns*w;rows=(len(arrays)+columns-1)//columns
        captions=[f"{row['id']} | {selection} | TVS s1, fixed epoch2",
                  'Changes: orange=added; blue=removed; white=retained road vs K-1. Last panel vs GT: green=TP; red=FP; magenta=FN; gray=ignore.']
        if audit:captions.append('Audit21: GT omits the audited road (single-reviewer e0 judgment); panels show TVS.')
        probe=ImageDraw.Draw(Image.new('RGB',(1,1)));lines=[]
        for text in captions:
            line=''
            for word in text.split():
                candidate=(line+' '+word).strip()
                if line and probe.textlength(candidate,font=caption_font)>width-48:lines.append(line);line=word
                else:line=candidate
            if line:lines.append(line)
        footer=40+70*len(lines);canvas=Image.new('RGB',(width,rows*(h+header)+footer),'#2B2B2B');draw=ImageDraw.Draw(canvas)
        for i,(array,title) in enumerate(zip(arrays,titles)):
            x=(i%columns)*w;y=(i//columns)*(h+header)
            draw.text((x+16,y+16),title,fill='white',font=title_font);canvas.paste(Image.fromarray(array),(x,y+header))
        for i,line in enumerate(lines):draw.text((24,rows*(h+header)+16+70*i),line,fill='white',font=caption_font)
        canvas.save(directory/(report_path.stem+'_'+name+'.png'),dpi=(300,300))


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
    def case(name,roads,err,values,domain='Urban',valid=10000):
        return dict(id=name,domain=domain,gt_road_pixels=roads,valid_pixels=valid,delta_err=err,
                    A=dict(zip([1,2,4,8],values)))
    cases=[case('below',99,-999,[.1,.2,.3,.99]),case('boundary',100,-10,[.1,.2,.3,.5]),
           case('best',500,-20,[.1,.2,.3,.4]),case('worse',500,30,[.1,.3,.2,.9]),
           case('worst',500,50,[.1,.2,.2,.8]),case('rising',500,0,[.1,.3,.4,.7]),
           case('zero_valid',0,-999,[.1,.2,.3,.9],valid=0),
           case('rural_plateau',100,5,[.2,.2,.3,.4],domain='Rural')]
    chosen=chosen_cases(cases,'Urban')
    assert [r['id'] for r,rule in chosen if rule==BEST_RULE]==['best','boundary']
    assert [r['id'] for r,rule in chosen if rule==WORST_RULE]==['worst','worse']
    assert [r['id'] for r,rule in chosen if rule==MONOTONIC_RULE]==['rising']
    assert not any(rule==MONOTONIC_RULE for _,rule in chosen_cases(cases,'Rural'))
    assert not chosen_cases(cases,'absent')
    assert is_eligible(cases[1]) and not is_eligible(cases[0]) and not is_eligible(cases[6])
    tie=case('rising_z',500,0,[.1,.3,.4,.7])
    assert [r['id'] for r,rule in chosen_cases(cases+[tie],'Urban') if rule==MONOTONIC_RULE]==['rising']
    print('MASK_SELECTION_SELF_CHECK_PASS (1pct inclusive; ignore/empty excluded; delta_err ranks; strict rise; ties; no fallback)')
    assert 'torch' not in sys.modules
    print('MASK_HELPERS_SELF_CHECK_PASS (no torch import, no CUDA)')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--self-check',action='store_true')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--from-scores',type=Path,help='Reuse complete scores.csv + scores.manifest.json; infer only chosen masks')
    args=parser.parse_args()
    if args.self_check:self_check();return
    if args.out is None:parser.error('--out is required for GPU rendering')
    out=args.out.resolve()
    if not out.is_relative_to(ROOT/'runs/figures/masks'):parser.error('Output must be under runs/figures/masks')
    if out.exists():raise FileExistsError('Use a fresh output directory')
    self_check()
    import numpy as np
    split_path=ROOT/'configs/val_split_seed0.json';split=json.loads(split_path.read_text())['Val-rep']
    dataset=Path(os.environ['EC523_DATA_DIR']);all_rows=[]
    for domain in ['Urban','Rural']:
        for name in sorted(split[domain]):
            all_rows.append(dict(id=domain.lower()+'/'+Path(name).stem,domain=domain,image=str(dataset/'Val'/domain/'images_png'/name),
                                 label=str(dataset/'Val'/domain/'masks_png'/name)))
    assert len(all_rows)==835 and len({r['id'] for r in all_rows})==835
    rng=np.random.default_rng(0);random_ids=set()
    for domain in ['Urban','Rural']:
        domain_ids=[r['id'] for r in all_rows if r['domain']==domain]
        random_ids.update(rng.choice(domain_ids,1 if args.smoke else 4,replace=False).tolist())
    with (ROOT/'runs/manual_audit/key.csv').open() as f:
        audit=next(r['id'] for r in csv.DictReader(f) if r['audit_no']=='21')
    assert audit in {r['id'] for r in all_rows}
    selected=sorted(random_ids|({audit} if not args.smoke else set()))
    rows=[r for r in all_rows if r['id'] in random_ids] if args.smoke else all_rows
    for row in rows:
        assert Path(row['image']).is_file() and Path(row['label']).is_file()
    out.mkdir(parents=True)
    checkpoint=ROOT/'runs/refiner_r6/TVS_s1/checkpoints/epoch_002.pt'
    provenance=dict(checkpoint_sha256=file_digest(checkpoint),draft_sha256=file_digest(ROOT/'runs/draft_head/A1-i/best.pt'),
                    split_sha256=file_digest(split_path),smoke=args.smoke)
    source_manifest=None
    if args.from_scores:
        scored,source_manifest=read_score_bundle(args.from_scores,[r['id'] for r in rows],provenance)
        trusted={r['id']:r for r in rows};scored=[dict(trusted[r['id']],**r) for r in scored]
        write_scores(out/'scores.csv',scored)
        copied_manifest=dict(source_manifest,scores_sha256=file_digest(out/'scores.csv'))
        (out/'scores.manifest.json').write_text(json.dumps(copied_manifest,indent=2)+'\n')
        panels,selection_summary=select_panels(scored,random_ids,audit,args.smoke)
        (out/'selection_summary.json').write_text(json.dumps(selection_summary,indent=2)+'\n')
        wanted={image_id for image_id,_ in panels};rows=[r for r in rows if r['id'] in wanted]
    else:scored=[]
    # The source scores are validated before any CUDA initialization.
    import torch
    from PIL import Image
    from scripts import train_refiner as runner, eval_stress
    from analysis.evaluate_draft_tta import average_d4_logits, binary_mask
    if not torch.cuda.is_available():raise RuntimeError('Real-image masks require a GPU job; CPU inference is forbidden')
    device=torch.device('cuda');torch.set_num_threads(1);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    encoder,head,_=runner.y0.load_frozen_probe(ROOT/'runs/draft_head/A1-i/best.pt',device)
    model,epoch=eval_stress.load_model(checkpoint,device,provenance['split_sha256']);assert epoch==2
    core_calls=[0]
    def hook(*_):core_calls[0]+=1
    handle=model.core.register_forward_hook(hook)
    retained={};pending=deque();core_checks=0;peak_bytes=0;start=time.perf_counter()
    # Keep ~0.92GiB of packed masks for a full scoring pass; no selection runs
    # until scores.csv is closed/fsynced. Recovery needs only chosen masks.
    pool_context=(nullcontext(None) if args.from_scores else ProcessPoolExecutor(max_workers=6,
        mp_context=mp.get_context('spawn'),initializer=metric_init,initargs=(os.environ['EC523_STARTER_DIR'],)))
    stream_context=nullcontext(None) if args.from_scores else (out/'scores.csv').open('x',newline='')
    with pool_context as pool,stream_context as score_stream:
        if score_stream is not None:
            score_writer=csv.DictWriter(score_stream,SCORE_FIELDS,lineterminator='\n');score_writer.writeheader();score_stream.flush()
        def consume(task):
            row,packed,future=task;row=dict(row,**future.result());scored.append(row)
            score_writer.writerow(score_record(row));score_stream.flush()
            retained[row['id']]=packed
            print(f"SCORED {row['id']} GT_road_fraction={row['gt_road_fraction']:.6f} delta_err={row['delta_err']} A0={row['A'][0]:.6f} A8={row['A'][8]:.6f}",flush=True)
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
                if args.from_scores:retained[row['id']]=packed
                else:
                    pending.append((row,packed,pool.submit(image_scores,(row['label'],packed))))
                    if len(pending)>=12:consume(pending.popleft())
            while pending:consume(pending.popleft())
        if score_stream is not None:score_stream.flush();os.fsync(score_stream.fileno())
    handle.remove()
    validate_score_rows(scored)
    manifest=dict(provenance,complete=True,score_images=len(scored),scores_sha256=file_digest(out/'scores.csv'),
                  scoring_core_checks=source_manifest['scoring_core_checks'] if source_manifest else core_checks)
    (out/'scores.manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f"SCORES_SAVED images={len(scored)} path={out/'scores.csv'}",flush=True)
    # Durable scores always exist before the CPU-only selection phase.
    panels,selection_summary=select_panels(scored,random_ids,audit,args.smoke)
    (out/'selection_summary.json').write_text(json.dumps(selection_summary,indent=2)+'\n')
    lookup={r['id']:r for r in scored}
    print('MASK_SELECTION '+json.dumps(selection_summary),flush=True)
    index=[]
    for image_id,selection in panels:
        row=lookup[image_id];name=selection+'_'+image_id.replace('/','_')+'.png'
        render(row,retained[image_id],selection,out/name,audit=selection.startswith('audit21'))
        index.append(dict(filename=name,id=image_id,domain=row['domain'],selection=selection,
                          selection_rule=RULE_TEXT[selection],gt_road_fraction=row['gt_road_fraction'],
                          gt_road_pixels=row['gt_road_pixels'],valid_pixels=row['valid_pixels'],delta_err=row['delta_err'],
                          **{f'A_K{k}':row['A'][k] for k in STAGES},
                          **{f'FP_K{k}':row['FP'][k] for k in STAGES},**{f'FN_K{k}':row['FN'][k] for k in STAGES}))
    with (out/'index.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(index[0]),lineterminator='\n');w.writeheader();w.writerows(index)
    report=dict(smoke=args.smoke,scored_images=len(scored),panels=len(index),random_ids=sorted(random_ids),
                audit21_id=audit,checkpoint_sha256=provenance['checkpoint_sha256'],split_sha256=provenance['split_sha256'],
                core_count_checks=core_checks,expected_core_count_checks=8*len(rows),
                scores_reused=bool(args.from_scores),score_images=len(scored),inferred_images=len(rows),
                scoring_core_count_checks=manifest['scoring_core_checks'],
                seconds=time.perf_counter()-start,peak_cuda_bytes=peak_bytes,
                official_metric_path='EC523_STARTER_DIR/metrics.py (image_counts then summarize)',
                selection='Random/audit unchanged; selected: GT road/valid >=1%, delta_err extremes and strict A1<A2<A4<A8 max A8-A1; ID tie-break; no fallback',
                selection_summary=selection_summary,slides_directory=str((ROOT/'runs/figures/slides/masks'/out.name).relative_to(ROOT)),
                training_note='TVS trained on Train+Val-sel; seed chosen on Val-rep; selected examples are descriptive and optimistic')
    (out/'run.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'README.md').write_text('# Observed TVS qualitative panels\n\nRGB | GT | TTA y0 | K1 | K2 | K4 | K8 | K8 vs GT.\n'
      'Orange=added, blue=removed, white=retained road relative to K-1 (including K3 and K7). These change colors are not correctness labels.\n'
      'The last panel compares K8 with GT: green=TP; red=FP; magenta=FN. GT-panel ignore regions are dark gray (#606060); retained roads are pure white (#FFFFFF).\n'
      'Random examples use default_rng(0), four per domain in full mode; random and audit21 samples are not GT-filtered. Selected cases require GT road/valid >=1%; use per-domain two smallest/two largest delta_err=(FP+FN)8-(FP+FN)0, plus the strict A1<A2<A4<A8 case maximizing A8-A1. Missing candidates are reported without relaxed replacements.\n'
      'Audit21 refers to the e0 reviewer case; panels show the final TVS model. The missing-GT statement is a reviewer judgment.\n'
      'Slide copies: runs/figures/slides/masks/JOB_FOLDER; row5=RGB/y0/K1/K4/K8-vs-GT, grid2x3=RGB/GT/y0 then K1/K4/K8-vs-GT.\n'
      'scores.csv and scores.manifest.json are saved before selection. Reuse with --from-scores into a fresh --out; only chosen masks are inferred again, without rescoring the dataset.\n'
      'Source: configs/val_split_seed0.json; runs/manual_audit/key.csv; A1-i best.pt; TVS_s1 epoch_002.pt; official image_counts/summarize.\n'
      'TVS includes Val-sel training and Val-rep seed selection; these panels are descriptive, not an independent selection result.\n')
    print('FIGURES_MASKS_SMOKE_COMPLETE' if args.smoke else 'FIGURES_MASKS_COMPLETE',flush=True)
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()

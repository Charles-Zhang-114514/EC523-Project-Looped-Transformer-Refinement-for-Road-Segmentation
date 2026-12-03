#!/usr/bin/env python3
"""Export small, source-labelled figure data without inference or metric code."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/figures_data'
DOMAINS = ('Overall', 'Urban', 'Rural')
METRICS = ('quality', 'road_iou', 'cldice', 'boundary_iou')
KS = (0, 1, 2, 4, 8)


def read(path):
    return json.loads((ROOT/path).read_text())


def scores(value):
    return value.get('scores', value)


def write(name, rows):
    assert rows
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/(name+'.csv')).open('w', newline='') as f:
        w = csv.DictWriter(f, fields, lineterminator='\n')
        w.writeheader(); w.writerows(rows)


def table(name, rows, note):
    write(name, rows)
    fields = list(rows[0])
    def cell(v):
        if v is None or v == '': return 'NA'
        return f'{v:.6f}' if isinstance(v, float) else str(v).replace('|', '/')
    text = ['# Observed '+name.replace('_', ' '), '', note, '',
            '| '+' | '.join(fields)+' |', '| '+' | '.join('---' for _ in fields)+' |']
    text += ['| '+' | '.join(cell(r.get(k)) for k in fields)+' |' for r in rows]
    (OUT/(name+'.md')).write_text('\n'.join(text)+'\n')


def L(groups, domain='Overall'):
    return sum(w*scores(groups[domain][str(k)])['quality'] for k,w in [(1,.2),(2,.2),(4,.6)])


def collect_quality_time():
    """Use the same measured E0 model-time axis for identical refiner structures."""
    path='results/wave3/s5/metrics.json';e0=read(path)
    sources=[('E0',e0['modes']['E0']['evaluation_groups'],path,'modes/E0/evaluation_groups'),
             ('CD s0',read('results/wave5/cd_bs/metrics.json')['runs']['CD_s0']['evaluation_groups'],
              'results/wave5/cd_bs/metrics.json','runs/CD_s0/evaluation_groups'),
             ('TVS s1',read('results/wave6/metrics.json')['runs']['TVS_s1']['evaluation_groups'],
              'results/wave6/metrics.json','runs/TVS_s1/evaluation_groups')]
    timing=[]
    for config,groups,value_path,field in sources:
        for k in KS[1:]:
            seconds=e0['resource_statistics']['E0']['Val-rep'][str(k)]['mean_seconds']
            timing.append(dict(config=config,K=k,A=scores(groups['Overall'][str(k)])['quality'],
                seconds_per_image=seconds,milliseconds_per_image=1000*seconds,gpu='NVIDIA L40S',
                scope='shared E0 synchronized init+step time; identical refiner architecture/per-step cost; no encoder/I/O',
                source_file='; '.join(dict.fromkeys([path,value_path])),
                source_field=f'resource_statistics/E0/Val-rep/{k}/mean_seconds * 1000; {field}/Overall/{k}/quality'))
    write('quality_time',timing)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    e0file='results/wave3/s5/metrics.json'; cdfile='results/wave5/cd_bs/metrics.json'; tvfile='results/wave6/metrics.json'
    e0=read(e0file); cd=read(cdfile); tv=read(tvfile)
    final={'E0':(e0['modes']['E0']['evaluation_groups'],e0file,'modes/E0/evaluation_groups'),
           'CD s0':(cd['runs']['CD_s0']['evaluation_groups'],cdfile,'runs/CD_s0/evaluation_groups'),
           'TVS s1':(tv['runs']['TVS_s1']['evaluation_groups'],tvfile,'runs/TVS_s1/evaluation_groups')}
    draftfile='results/draft_head_v3/metrics.json'
    drafts={r['domain']:(r,i) for i,r in enumerate(read(draftfile)['tta_comparisons'])
            if r['arm']=='A1-i' and r['seed']==0 and r['split']=='Val-rep'}
    curves=[]
    for config,(groups,path,pointer) in final.items():
        for domain in DOMAINS:
            for k in KS:
                value=drafts[domain][0]['d4'] if k==0 else scores(groups[domain][str(k)])
                for metric in METRICS:
                    curves.append(dict(config=config,domain=domain,K=k,metric=metric,value=value[metric],
                        source_file=draftfile if k==0 else path,
                        source_field=f"tta_comparisons/{drafts[domain][1]}/d4/{metric}" if k==0 else f'{pointer}/{domain}/{k}/{metric}'))
    write('k_curves',curves)
    collect_quality_time()
    ho=read('results/wave5/holdout/metrics.json')['run'];holdout=[]
    for split,key in [('Held-out Train','holdout_curve'),('Val-sel','selection_curve')]:
        for i,row in enumerate(ho[key]):
            for domain in DOMAINS:
                holdout.append(dict(split=split,domain=domain,epoch=row['epoch'],L=row['L_by_domain'][domain],
                    source_file='results/wave5/holdout/metrics.json',source_field=f'run/{key}/{i}/L_by_domain/{domain}'))
    write('holdout',holdout)
    interventions=[]
    labels={'none':'Original','reset-state':'Inference reset-state','no-mask-feedback':'Inference y0 feedback + residual reset'}
    for seed in range(3):
        path=f'results/exp_infer/e0_v2_s{seed}/metrics.json';d=read(path)
        for mode,label in labels.items():
            groups=d['evaluation']['ablations'][mode]['groups']
            for domain in DOMAINS:
                for k in KS:
                    key='y0_draft' if k==0 else str(k)
                    interventions.append(dict(config=label,seed=seed,domain=domain,K=k,A=scores(groups[domain][key])['quality'],
                        source_file=path,source_field=f'evaluation/ablations/{mode}/groups/{domain}/{key}/scores/quality'))
        for group,label in [('e1_reset','Retrained reset-state'),('e3_single','Single-step training')]:
            path=f'results/exp/{group}_s{seed}/metrics.json';d=read(path)
            for domain in DOMAINS:
                for k in KS:
                    key='y0_draft' if k==0 else str(k)
                    interventions.append(dict(config=label,seed=seed,domain=domain,K=k,A=scores(d['evaluation']['groups'][domain][key])['quality'],
                        source_file=path,source_field=f'evaluation/groups/{domain}/{key}/scores/quality'))
    path='results/infer_probe/metrics.json'
    for i,row in enumerate(read(path)['intervention_comparison']['rows']):
        if row['mode']!='y0_answer_keep_residual':continue
        for k in KS:
            if k==0:
                path0=f"results/exp_infer/e0_v2_s{row['seed']}/metrics.json"
                value=scores(read(path0)['evaluation']['groups'][row['domain']]['y0_draft'])['quality']
            else:value=row['A'][str(k)]
            interventions.append(dict(config='y0 feedback; keep residual',seed=row['seed'],domain=row['domain'],K=k,A=value,
                source_file=path0 if k==0 else path,source_field=f"evaluation/groups/{row['domain']}/y0_draft/scores/quality" if k==0 else f'intervention_comparison/rows/{i}/A/{k}'))
    assert len(interventions)==6*3*3*5
    write('interventions',interventions)
    public=[('Midway v2',41.18,[[45.12,45.11,45.36],[57.65,57.68,57.63],[6.33,6.36,6.42]],[[45.10,45.13,45.38],[57.25,57.42,57.40],[6.30,6.32,6.38]]),
            ('e6 s0',42.21,[[44.35,44.72,45.35],[61.19,61.19,61.01],[6.90,7.02,7.16]],[[44.21,44.57,45.18],[60.84,61.02,60.70],[6.84,6.99,7.09]]),
            ('TVS s1 + TTA',42.42,[[44.53,44.80,45.37],[61.88,61.66,61.43],[6.87,6.93,7.06]],[[44.61,44.89,45.44],[61.57,61.45,61.34],[6.90,6.95,7.08]])]
    leader=[];checks=[]
    for label,total,clean,stress in public:
        qualities={}
        for split,data in [('Clean',clean),('Stress',stress)]:
            for i,k in enumerate([1,2,4]):
                a=.5*data[0][i]+.3*data[1][i]+.2*data[2][i];qualities[split,k]=a
                leader.append(dict(config=label,split=split,K=k,IoU=data[0][i],clDice=data[1][i],BIoU=data[2][i],A=a,
                    source_file='User-provided public leaderboard snapshot (2026-12-02)',source_field=f'{label}/{split}/K{k}; A=0.5*IoU+0.3*clDice+0.2*BIoU; percentage points'))
        recomputed=.2*qualities['Clean',1]+.2*qualities['Clean',2]+.4*qualities['Clean',4]+.2*qualities['Stress',4]
        assert abs(recomputed-total)<=.01
        checks.append(dict(config=label,reported=total,recomputed=recomputed,difference=recomputed-total,
            source_file='leaderboard.csv',source_field='0.2*Clean_A1+0.2*Clean_A2+0.4*Clean_A4+0.2*Stress_A4'))
    write('leaderboard',leader);table('leaderboard_check',checks,'Observed checks use rounded public components; tolerance is0.01 percentage points.')
    registry={};descriptions={};baselines={};decisions={}
    def register(name,seed,groups,path,field,change,baseline,outcome):
        registry.setdefault(name,{})[seed]=(groups,path,field)
        descriptions[name]=change;baselines[name]=baseline;decisions[name]=outcome
    changes={'e0_v2':'linear draft; shared v2 refiner','e1_reset':'retrain with reset-state','e2_nofb':'retrain without answer feedback','e3_single':'one-step training','e4_untied':'untied step weights','e5_noadd':'remove additive residual','e6_convdraft':'conv_up initial draft','e7_stepw':'increasing step loss weights','e8_randk':'random training depth','e9_posw2':'positive BCE weight 2'}
    for p in sorted((ROOT/'results/exp').glob('*/metrics.json')):
        if p.parent.name.endswith('_rerun'):continue
        name,seed=p.parent.name.rsplit('_s',1);path=p.relative_to(ROOT).as_posix();d=read(path)
        register(name,int(seed),d['evaluation']['groups'],path,'evaluation/groups',changes[name],
                 'e6_convdraft' if name in ['e7_stepw','e8_randk','e9_posw2'] else 'e0_v2','Descriptive comparison; retain archived selection rules')
    for name,(groups,path,field) in final.items():register(name,0 if name!='TVS s1' else 1,groups,path,field,'Fixed selected checkpoint',None,'Descriptive selected model; not a three-seed mean')
    for path,prefix in [('results/wave2/refiner/metrics.json',''),('results/wave3/refiner_d4/metrics.json',''),('results/wave4/detail_head/metrics.json',''),('results/wave5/cd_bs/metrics.json',''),('results/wave6/metrics.json','')]:
        d=read(path)
        for run,r in d['runs'].items():
            name,seed=run.rsplit('_s',1)
            baseline={'RS':'E0','RW':'E0','RS_D4':'RS','RW_D4':'RW','DR_S':'RS_D4','DR_W':'RW_D4','CD':'RS_D4','BS':'RS_D4','P8':'CD','W':'RW_D4','TVS':'CD'}[name]
            change={'RS':'TTA draft; retrain from scratch','RW':'TTA draft; fine-tune e6','RS_D4':'RS + D4 training','RW_D4':'RW + D4 training','DR_S':'RS-D4 + detail recovery','DR_W':'RW-D4 + detail recovery','CD':'RS-D4 + draft corruption P=0.5','BS':'bounded deltas + increasing step weights','P8':'draft corruption P=0.8','W':'RW-D4 + draft corruption','TVS':'Train + Val-sel; fixed epoch2; seed selected on Val-rep'}[name]
            register(name,int(seed),r['evaluation_groups'],path,f'runs/{run}/evaluation_groups',change,baseline,str(d.get('outcome','See archived decisions')))
    wave1='results/wave1/ensemble_bias/metrics.json';w=read(wave1)
    for name,groups in w['splits']['Val-rep']['groups'].items():
        register('Ensemble '+name,0,groups,wave1,f'splits/Val-rep/groups/{name}','Draft ensemble + TTA', 'E0','Observed archived ensemble comparison did not adopt an ensemble')
    register('Bias',0,w['biased_val_rep'],wave1,'biased_val_rep','Val-sel selected output bias','E0','Observed archived bias was not adopted')
    for name in ['S5a','S5b']:
        register(name,0,e0['modes'][name]['evaluation_groups'],e0file,f'modes/{name}/evaluation_groups','Step-internal D4 views','E0',e0['outcome'])
    ho_path='results/wave5/holdout/metrics.json'
    register('HO',0,ho['evaluation_groups'],ho_path,'run/evaluation_groups','Train holdout 100/domain','RS_D4','Diagnostic; no adoption decision')
    for plotted,label in [('Original','Inference original'),('Inference reset-state','Inference reset-state'),
                           ('Inference y0 feedback + residual reset','Inference y0 feedback + residual reset'),
                           ('y0 feedback; keep residual','Inference y0 feedback; keep residual')]:
        for seed in range(3):
            sub=[r for r in interventions if r['config']==plotted and r['seed']==seed and r['K']!=0]
            groups={domain:{str(r['K']):{'quality':r['A']} for r in sub if r['domain']==domain} for domain in DOMAINS}
            register(label,seed,groups,sub[0]['source_file'],sub[0]['source_field'].rsplit('/',1)[0],
                     plotted+'; unchanged checkpoint at inference','Inference original','Descriptive mandatory intervention; no model reselection')
    seed_rows=[];summary=[]
    for name,seeds in registry.items():
        if name in ['CD s0','TVS s1']:continue
        reference=registry.get(baselines[name],{})
        same_seeds=set(seeds)&set(reference)
        vals=[];deltas=[]
        for seed,(groups,path,field) in sorted(seeds.items()):
            value=L(groups);vals.append(value)
            base=reference.get(seed)
            # E0 is a fixed reference, not a fabricated three-seed paired baseline.
            kind='seed-paired' if base and baselines[name]!='E0' else 'fixed E0 reference' if baselines[name]=='E0' else 'NA'
            if baselines[name]=='E0':base=reference[0]
            delta=value-L(base[0]) if base else None
            if delta is not None:deltas.append(delta)
            stress=read(path).get('runs',{}).get(f'{name}_s{seed}',{}).get('Val_rep_LB',{}).get('Overall')
            seed_rows.append(dict(variant=name,seed=seed,L=value,LB=stress,baseline=baselines[name],delta_L=delta,contrast=kind,
                source_file=path+(('; '+base[1]) if base else ''),source_field=field+'; L=0.2*A1+0.2*A2+0.6*A4'))
        summary.append(dict(variant=name,change=descriptions[name],n=len(vals),mean_L=mean(vals),sample_std_L=stdev(vals) if len(vals)>1 else None,
            mean_plus_minus_sd_L=f'{mean(vals):.6f} +/- {stdev(vals):.6f}' if len(vals)>1 else f'{mean(vals):.6f} (n=1; SD unavailable)',
            baseline=baselines[name],mean_delta_L=mean(deltas) if deltas else None,
            paired_deltas='; '.join(f"s{r['seed']}:{r['delta_L']:+.6f}" for r in seed_rows if r['variant']==name and r['delta_L'] is not None),
            comparison='fixed E0 reference, not seed-paired' if baselines[name]=='E0' else 'same-seed pairs' if deltas else 'NA',
            observation=('Observed mean L '+('higher' if mean(deltas)>0 else 'lower' if mean(deltas)<0 else 'equal')+' versus reference; archived outcome: '+decisions[name]) if deltas else decisions[name],source_file='; '.join(sorted({v[1] for v in seeds.values()}|{v[1] for v in reference.values()})),
            source_field='L derived from saved Overall quality at K1/2/4; sample standard deviation ddof=1'))
    write('refiner_seeds',seed_rows)
    table('refiner_summary',summary,'Observed arithmetic contrasts only. All rows use L, even when original checkpoint selection used a different proxy. N=1 has no estimated seed standard deviation. TVS uses Val-sel for training and Val-rep for seed selection; its selected score is optimistic. Draft-only LoRA experiments are not refiner variants.')
    resourcefile='results/resources/metrics.json';res=read(resourcefile);resources=[]
    for i,r in enumerate(res['parameters']):
        resources.append(dict(kind='parameters',run=r['experiment'],gpu='',parameters=r['values']['trainable_total'],
            source_file=resourcefile,source_field=f'parameters/{i}/values; '+r['source']))
    for component,value in res['frozen_parameters']['values'].items():
        resources.append(dict(kind='frozen parameters (linear-draft setup)',run=component,gpu='',parameters=value,
            source_file=resourcefile,source_field='frozen_parameters/values/'+component))
    draft_path='results/draft_head/A1-i/metrics.json';draft_info=read(draft_path)
    resources.append(dict(kind='conv_up draft head parameters',run='A1-i s0',gpu='',parameters=draft_info['trainable_parameters'],
        source_file=draft_path,source_field='trainable_parameters'))
    for i,r in enumerate(res['training']):
        resources.append(dict(kind='training',run=r['run'],gpu=r['gpu'],train_seconds=r['train_seconds'],job_seconds=r['job_seconds'],
            train_GiB=r['peak_train_cuda_bytes']/2**30,allocated_GPU_hours=r['allocated_gpu_hours'],
            source_file=resourcefile,source_field=f'training/{i}'))
    for i,r in enumerate(res['inference']):
        resources.append(dict(kind='historical inference',run='e0 v2',gpu=r['gpu'],K=r['K'],scope=r['measurement'],phase=r['phase'],seconds_per_image=r['seconds_per_image'],
            phase_GiB=r['peak_cuda_bytes']/2**30 if r['peak_cuda_bytes'] is not None else None,source_file=resourcefile,source_field=f'inference/{i}'))
    for path in ['results/wave2/refiner/metrics.json','results/wave3/refiner_d4/metrics.json','results/wave4/detail_head/metrics.json','results/wave5/cd_bs/metrics.json','results/wave5/holdout/metrics.json',tvfile]:
        for i,r in enumerate(read(path)['jobs']):
            seconds=r.get('wall_seconds',r.get('elapsed_seconds'));peak=r.get('training_peak_cuda_bytes',r.get('peak_cuda_bytes'))
            resources.append(dict(kind='wave job',run=r.get('run',r.get('job_id')),gpu=r.get('gpu'),job_seconds=seconds,
                allocated_GPU_hours=seconds/3600 if seconds is not None else None,train_GiB=peak/2**30 if peak is not None else None,source_file=path,source_field=f'jobs/{i}'))
    for pkg,job in [('tvs',8894869),('cd',8894870)]:
        path=f'runs/submission_tta_acceptance/{pkg}/{job}/metrics.json'
        for label,r in read(path)['runs'].items():
            run=r['run']
            for phase,m in run['phases'].items():
                resources.append(dict(kind='submission acceptance',run=pkg+' '+label,gpu='NVIDIA L40S',parameters=run['parameters'],K=run['steps'],phase=phase,
                    seconds_per_image=m['seconds']/run['number_of_images'],phase_GiB=m['peak_cuda_allocated_bytes']/2**30,
                    scope='phase wall time incl. model loading and I/O; clean K4 has traces',source_file=path,source_field=f'runs/{label}/run/phases/{phase}'))
    fields=list(dict.fromkeys(k for r in resources for k in r));resources=[{k:r.get(k) for k in fields} for r in resources]
    table('resources',resources,'Observed measurements retain GPU type and timing scope. Do not average across GPUs or interpret job wall time as GPU utilization. NA means not recorded.')
    text=(ROOT/'results/manual_audit/summary.md').read_text();audit=[]
    for line in text.splitlines():
        if line.startswith('| ') and not line.startswith('| red_main') and not line.startswith('| real_road_pct'):
            cells=[x.strip() for x in line.strip('|').split('|')]
            if len(cells)==6 and cells[0] in ['A','A+C','B','B+A','C','D']:
                audit.append(dict(category=cells[0],cases=int(cells[1]),median_delta_A=float(cells[2]),median_added_precision=float(cells[3]),
                    median_real_road_pct=float(cells[4]),rated_cases=int(cells[5]),source_file='results/manual_audit/summary.md',source_field=f'red_main table / {cells[0]}'))
    assert sum(r['cases'] for r in audit)==30
    table('manual_audit',audit,'Observed one reviewer,30 selected Urban degradation cases, e0 v2 seed0 with linear draft. Mixed categories are unchanged; this is not a random prevalence estimate. A=unlabelled real roads; B=incomplete labels; C=incorrect additions; D=almost no red.')
    write_documentation()
    print('Collected CSVs:',len(list(OUT.glob('*.csv'))))


def write_documentation():
    text = """# Figure data and provenance

Run from the repository root after sourcing env.sh, with OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1.
Run `python analysis/figures/collect.py`, then `python analysis/figures/plot.py --figure NAME` separately for each figure.
Every CSV row contains source_file and source_field. Scalars are copied or explicitly computed arithmetic; no official metric is reimplemented.

| Artifact (PNG300dpi + SVG in runs/figures/) | CSV | Source files and fields |
| --- | --- | --- |
| k_curves | k_curves.csv | results/wave3/s5/metrics.json:modes/E0/evaluation_groups; results/wave5/cd_bs/metrics.json:runs/CD_s0/evaluation_groups; results/wave6/metrics.json:runs/TVS_s1/evaluation_groups; results/draft_head_v3/metrics.json:tta_comparisons[A1-i,s0,Val-rep].d4 supplies K0 |
| k_components | k_curves.csv | Same sources as k_curves; road_iou, cldice, boundary_iou, each domain |
| quality_time | quality_time.csv | All three curves share results/wave3/s5/metrics.json:resource_statistics/E0/Val-rep/*/mean_seconds multiplied by1000 (ms/image), using identical refiner architecture/per-step cost on L40S; A from the K-curve sources |
| holdout | holdout.csv | results/wave5/holdout/metrics.json:run/holdout_curve and run/selection_curve, epoch and L_by_domain; stars mark per-domain maxima |
| interventions | interventions.csv | results/exp_infer/e0_v2_s*/metrics.json:evaluation/ablations/*/groups/*/*/scores/quality; results/infer_probe/metrics.json:intervention_comparison/rows, y0_answer_keep_residual; results/exp/e1_reset_s* and e3_single_s*/metrics.json:evaluation/groups; three seeds, sample SD |
| leaderboard | leaderboard.csv | User-provided public leaderboard components in the 2026-12-02 task; A=0.5 IoU+0.3 clDice+0.2 BIoU, all in percentage points |
| refiner_summary.md/csv | refiner_seeds.csv | results/exp/*/metrics.json:evaluation/groups; results/exp_infer/e0_v2_s*/metrics.json:evaluation/ablations and results/infer_probe/metrics.json:intervention_comparison/rows; results/wave1/ensemble_bias/metrics.json:splits/Val-rep/groups and biased_val_rep; results/wave2/refiner, wave3/s5 and refiner_d4, wave4/detail_head, wave5/cd_bs and holdout, wave6/metrics.json:runs/*/evaluation_groups (or run/evaluation_groups for HO); L=0.2 A1+0.2 A2+0.6 A4 |
| resources.md/csv | resources.csv | results/resources/metrics.json:parameters, frozen_parameters, training, inference; results/draft_head/A1-i/metrics.json:trainable_parameters; wave2-6 job records; both submission acceptance metrics.json:runs/*/run/phases |
| manual_audit.md/csv | manual_audit.csv | results/manual_audit/summary.md:red_main category table, already aggregated judgments |
| leaderboard_check.md/csv | leaderboard_check.csv | leaderboard.csv; total=0.2 Clean A1+0.2 Clean A2+0.4 Clean A4+0.2 Stress A4; compare with supplied totals to tolerance0.01 |

Only these new figure CSVs/Markdown and analysis scripts are tracked. Rendered images remain under runs/.

Observed limitations:
- TVS is trained on Train+Val-sel and its seed was selected on Val-rep; the selected TVS score is optimistic. Plot annotations retain this distinction.
- Original e0/e6 draft setups differ; intervention plots use the linear draft without TTA, while final-pipeline K curves use the common D4 TTA conv_up draft.
- Refiner summary uses a common descriptive L even when original selection used0.25/0.25/0.5. It does not reselect any checkpoint. Its observation column preserves archived outcomes.
- E0 is one fixed reference: RS/RW and inference-only comparisons against it are not seed-paired estimates. N=1 rows have no seed SD. Other pairs use the same seed. No statistical significance is claimed.
- Quality/time uses a shared E0 synchronized model-time axis on L40S for E0/CD/TVS (same architecture/per-step cost); CD/TVS do not have independent latency measurements in that figure. Encoder and I/O are excluded. Historical resource-table measurements retain their separate scope and GPU type.
- Missing resource fields are NA. The resource table does not infer missing GPU hours or extrapolate K values.
- The manual audit is one reviewer on30 selected Urban degradation cases from linear-draft e0, not a prevalence estimate or an audit of the current TVS model.
- Leaderboard components are rounded inputs; recomputed totals need only agree within0.01, not match every printed decimal.

GPU mask workflow uses analysis/figures/make_masks.py and jobs/figures_masks.qsub.
Run SMOKE=1 first (two images, one per domain), inspect output, then SMOKE=0 (full835-image ranking).
Outputs: runs/figures/masks/smoke_JOB_ID or full_JOB_ID, with index.csv/run.json/README.md; mask slides also go to runs/figures/slides/masks/JOB_FOLDER. Numeric slide variants use plot.py --slides and preserve report originals.
Only one process initializes CUDA. Spawned workers call the official image_counts/summarize on CPU.
Full random examples use default_rng(0), Urban then Rural, sorted split filenames, four per domain.
Selected cases require GT road pixels / valid pixels >=1%; per domain, select two smallest/two largest delta_err=(FP+FN)8-(FP+FN)0, plus the strict A1<A2<A4<A8 case with maximum A8-A1. Ties break by ID; missing qualifying cases are reported, never replaced by relaxed rules.
Audit21 ID is read from runs/manual_audit/key.csv at runtime. Dataset-derived images and indexes are never tracked.
Changes in a K panel compare K to K-1, including the undisplayed K3 and K7; colors are not correctness labels.
"""
    (OUT/'README.md').write_text(text)
    runtime=ROOT/'runs/figures';runtime.mkdir(parents=True,exist_ok=True)
    (runtime/'README.md').write_text(text)
    slides=runtime/'slides';slides.mkdir(parents=True,exist_ok=True)
    (slides/'README.md').write_text('# Slide copies\n\n'
        'k_curves, holdout, interventions, leaderboard and quality_time: PNG300dpi plus SVG,4800x2700 (16:9), '
        'background #2B2B2B, white text/axes,20pt axis titles, unchanged curve colors.\n'
        'Source files and exact fields are the corresponding rows in ../README.md and results/figures_data/*.csv. '
        'The shared quality_time axis uses E0 model milliseconds/image on L40S for all three identical refiner structures.\n'
        'Dataset-derived slides are generated only by the GPU mask job under masks/JOB_FOLDER: '
        'row5=RGB/y0/K1/K4/K8-vs-GT; grid2x3=RGB/GT/y0 then K1/K4/K8-vs-GT. '
        'They reuse the same predictions and retain orange/blue change colors and green/red/magenta TP/FP/FN colors.\n')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quality-time-only',action='store_true')
    args=parser.parse_args()
    if args.quality_time_only:
        collect_quality_time();write_documentation()
    else:main()

#!/usr/bin/env python3
"""Fast checks of source-labelled exports and numeric plot artifacts only."""
import ast
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'results/figures_data'


def rows(name):
    with (DATA/(name+'.csv')).open() as f:return list(csv.DictReader(f))


def main():
    for path in DATA.glob('*.csv'):
        with path.open() as f:data=list(csv.DictReader(f))
        assert data and all(r['source_file'] and r['source_field'] for r in data),path
        for r in data:
            for source in r['source_file'].split('; '):
                if source.startswith('User-provided'):continue
                assert (ROOT/source).is_file() or (DATA/source).is_file(),source
    curves=rows('k_curves');assert len(curves)==180
    identities={(r['config'],r['domain'],r['K'],r['metric']) for r in curves}
    assert len(identities)==len(curves)
    for domain in ['Overall','Urban','Rural']:
        for metric in ['quality','road_iou','cldice','boundary_iou']:
            assert len({r['value'] for r in curves if r['domain']==domain and r['metric']==metric and r['K']=='0'})==1
    archive=json.loads((ROOT/'results/wave6/metrics.json').read_text())
    for r in curves:
        if r['config']=='TVS s1' and r['K']!='0':
            assert float(r['value'])==archive['runs']['TVS_s1']['evaluation_groups'][r['domain']][r['K']][r['metric']]
    timing=rows('quality_time');assert len(timing)==12
    reference=json.loads((ROOT/'results/wave3/s5/metrics.json').read_text())
    for k in ['1','2','4','8']:
        group=[r for r in timing if r['K']==k]
        assert len(group)==3 and len({r['milliseconds_per_image'] for r in group})==1
        assert all(float(r['milliseconds_per_image'])==1000*reference['resource_statistics']['E0']['Val-rep'][k]['mean_seconds'] for r in group)
    slide_names=['k_curves','holdout','interventions','leaderboard','quality_time']
    if (ROOT/'runs/figures/slides/quality_time.png').exists():
        for name in slide_names:
            path=ROOT/'runs/figures/slides'/(name+'.png')
            with Image.open(path) as im:
                assert im.size==(4800,2700) and im.getpixel((0,0))[:3]==(43,43,43)
                assert all(abs(d-300)<.1 for d in im.info['dpi'])
            assert ET.parse(path.with_suffix('.svg')).getroot().tag.endswith('svg')
    interventions=rows('interventions')
    assert len(interventions)==270 and len({(r['config'],r['seed'],r['domain'],r['K']) for r in interventions})==270
    assert len({r['config'] for r in interventions})==6
    assert sum(int(r['cases']) for r in rows('manual_audit'))==30
    for r in rows('leaderboard_check'):
        assert abs(float(r['reported'])-float(r['recomputed']))<=.01
        print('LEADERBOARD_CHECK',r['config'],r['reported'],r['recomputed'])
    for name in ['k_curves','k_components','quality_time','holdout','interventions','leaderboard']:
        png=ROOT/'runs/figures'/(name+'.png');svg=png.with_suffix('.svg')
        with Image.open(png) as im:
            assert all(abs(d-300)<.1 for d in im.info['dpi'])
            assert im.width>=3000 and im.height>=1200
        assert ET.parse(svg).getroot().tag.endswith('svg')
        assert png.stat().st_size<50*1024**2 and svg.stat().st_size<50*1024**2
    for path in (ROOT/'analysis/figures').glob('*.py'):ast.parse(path.read_text(),filename=str(path))
    print('FIGURES_DATA_CHECK_PASS')


if __name__=='__main__':main()

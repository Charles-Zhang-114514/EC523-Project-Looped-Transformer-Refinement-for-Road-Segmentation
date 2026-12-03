"""CPU-only mask selection, summary and durable score recovery regressions."""
import ast
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest

from analysis.figures import make_masks as masks


def row(name='u',domain='Urban',roads=100,valid=10000,delta=0,values=(.1,.2,.3,.4)):
    fp={k:100 for k in masks.STAGES};fn={k:50 for k in masks.STAGES}
    fp[8]=150+delta;fn[8]=0
    if valid==0:fp={k:0 for k in masks.STAGES};fn={k:0 for k in masks.STAGES};delta=0
    return dict(id=domain.lower()+'/'+name,domain=domain,gt_road_pixels=roads,valid_pixels=valid,
                gt_road_fraction=roads/valid if valid else 0.,delta_err=delta,
                A=dict(zip(masks.STAGES,(.05,*values))),FP=fp,FN=fn)


class FigureSelectionTests(unittest.TestCase):
    def fixtures(self):
        return [row('below',roads=99,delta=-100,values=(.1,.2,.3,.99)),
                row('boundary',roads=100,delta=-10,values=(.1,.2,.3,.5)),
                row('best',delta=-20,values=(.1,.2,.3,.4)),
                row('worse',delta=30,values=(.1,.3,.2,.9)),
                row('worst',delta=50,values=(.1,.2,.2,.8)),
                row('rising',delta=0,values=(.1,.3,.4,.7)),
                row('invalid',roads=0,valid=0),
                row('plateau',domain='Rural',values=(.1,.2,.2,.3))]

    def test_gt_fraction_threshold_is_inclusive_and_uses_valid_pixels(self):
        self.assertTrue(masks.is_eligible(row(roads=1,valid=100)))
        self.assertTrue(masks.is_eligible(row(roads=100,valid=10000)))
        self.assertFalse(masks.is_eligible(row(roads=99,valid=10000)))
        self.assertFalse(masks.is_eligible(row(roads=0,valid=0)))

    def test_error_extremes_are_filtered_and_ranked_in_correct_directions(self):
        chosen=masks.chosen_cases(self.fixtures(),'Urban')
        self.assertEqual([r['id'] for r,k in chosen if k==masks.BEST_RULE],['urban/best','urban/boundary'])
        self.assertEqual([r['id'] for r,k in chosen if k==masks.WORST_RULE],['urban/worst','urban/worse'])
        self.assertNotIn('urban/below',[r['id'] for r,_ in chosen])

    def test_monotonic_maximizes_A8_minus_A1_and_rejects_plateaus(self):
        chosen=masks.chosen_cases(self.fixtures(),'Urban')
        self.assertEqual([r['id'] for r,k in chosen if k==masks.MONOTONIC_RULE],['urban/rising'])
        self.assertFalse(masks.monotonic(row(values=(.1,.2,.2,.9))))
        self.assertFalse(masks.monotonic(row(values=(.1,.3,.2,.9))))

    def test_ties_use_id_and_do_not_depend_on_input_order(self):
        rows=[row('b'),row('a'),row('c')]
        for order in [rows,list(reversed(rows))]:
            chosen=masks.chosen_cases(order,'Urban')
            self.assertEqual([r['id'] for r,k in chosen if k==masks.BEST_RULE],['urban/a','urban/b'])
            self.assertEqual([r['id'] for r,k in chosen if k==masks.MONOTONIC_RULE],['urban/a'])

    def test_selection_summary_counts_and_ids(self):
        summary=masks.summarize_selection(self.fixtures())
        self.assertEqual(summary['Urban']['scored'],7)
        self.assertEqual(summary['Urban']['eligible'],5)
        self.assertEqual(summary['Urban']['strictly_rising'],3)
        self.assertEqual(len(summary['Urban']['selected']),5)
        self.assertEqual(summary['Rural']['scored'],1)
        self.assertEqual(summary['Rural']['strictly_rising'],0)
        self.assertEqual(summary['Urban']['selected'][-1]['id'],'urban/rising')

    def test_empty_domain_and_no_monotonic_candidate_do_not_relax_rules(self):
        summary=masks.summarize_selection([])
        self.assertEqual(summary['Urban'],dict(scored=0,eligible=0,strictly_rising=0,selected=[]))
        self.assertEqual(masks.chosen_cases(self.fixtures(),'Other'),[])
        self.assertFalse(any(k==masks.MONOTONIC_RULE for _,k in masks.chosen_cases(self.fixtures(),'Rural')))

    def test_random_and_audit_are_not_filtered(self):
        rows=self.fixtures();panels,summary=masks.select_panels(rows,{'urban/below'},'urban/invalid',False)
        self.assertIn(('urban/below','random_seed0_unselected'),panels)
        self.assertIn(('urban/invalid','audit21_GT_omits_road'),panels)
        self.assertEqual(summary,masks.summarize_selection(rows))
        smoke,_=masks.select_panels(rows,{'urban/below'},'missing',True)
        self.assertNotIn(('missing','audit21_GT_omits_road'),smoke)

    def test_main_does_not_shadow_module_function_names(self):
        tree=ast.parse(Path(masks.__file__).read_text())
        names={n.name for n in tree.body if isinstance(n,ast.FunctionDef)}
        for node in tree.body:
            if isinstance(node,ast.FunctionDef):
                assigned={n.id for n in ast.walk(node) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)}
                self.assertFalse(assigned & names,(node.name,assigned & names))


class ScoreRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=masks.ROOT/'runs')
        self.addCleanup(self.temp.cleanup);self.path=Path(self.temp.name)/'scores.csv'
        self.rows=[row('u',delta=-20),row('r',domain='Rural')]
        self.provenance=dict(checkpoint_sha256='refiner',draft_sha256='draft',split_sha256='split',smoke=True)

    def bundle(self):
        masks.write_scores(self.path,self.rows)
        manifest=dict(self.provenance,complete=True,score_images=len(self.rows),
                      scores_sha256=masks.file_digest(self.path),scoring_core_checks=8*len(self.rows))
        self.path.with_suffix('.manifest.json').write_text(json.dumps(manifest))

    def test_csv_roundtrip_and_selection_replay(self):
        self.bundle();loaded,manifest=masks.read_score_bundle(self.path,[r['id'] for r in self.rows],self.provenance)
        self.assertEqual(loaded,self.rows)
        self.assertTrue(manifest['complete'])
        self.assertEqual(masks.summarize_selection(loaded),masks.summarize_selection(self.rows))
        with self.path.open() as stream:fields=csv.DictReader(stream).fieldnames
        self.assertTrue(set(masks.SCORE_FIELDS)<=set(fields))

    def test_roundtrip_remains_after_selection_exception(self):
        self.bundle()
        with self.assertRaisesRegex(ValueError,'fixed'):
            masks.select_panels(masks.read_scores(self.path),{'missing'},'missing',False)
        self.assertEqual(masks.read_scores(self.path),self.rows)

    def test_wrong_split_provenance_and_incomplete_bundle_are_rejected(self):
        self.bundle()
        with self.assertRaisesRegex(ValueError,'split/smoke'):
            masks.read_score_bundle(self.path,['urban/other'],self.provenance)
        with self.assertRaisesRegex(ValueError,'provenance'):
            masks.read_score_bundle(self.path,[r['id'] for r in self.rows],dict(self.provenance,draft_sha256='other'))
        p=self.path.with_suffix('.manifest.json');manifest=json.loads(p.read_text());manifest['complete']=False;p.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            masks.read_score_bundle(self.path,[r['id'] for r in self.rows],self.provenance)

    def test_hash_tampering_is_rejected(self):
        self.bundle();self.path.write_text(self.path.read_text()+'\n')
        with self.assertRaisesRegex(ValueError,'SHA256'):
            masks.read_score_bundle(self.path,[r['id'] for r in self.rows],self.provenance)

    def test_bad_score_rows_are_rejected(self):
        for field,value in [('gt_road_fraction',.5),('delta_err',999)]:
            rows=copy.deepcopy(self.rows);rows[0][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):masks.write_scores(self.path,rows)
        with self.assertRaisesRegex(ValueError,'unique'):masks.write_scores(self.path,self.rows*2)
        rows=copy.deepcopy(self.rows);rows[0]['A'][8]=float('nan')
        with self.assertRaisesRegex(ValueError,'saved A'):masks.write_scores(self.path,rows)


if __name__=='__main__':unittest.main()

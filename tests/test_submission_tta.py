"""Synthetic TTA order, legacy byte parity and independent acceptance helpers."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import types
import unittest
from unittest.mock import patch
import zipfile
import numpy as np
from PIL import Image
import torch
from torch import nn
from submission import baseline, predict
from analysis.evaluate_draft_tta import average_d4_logits
from scripts import submission_tta_acceptance as acceptance
from tests import test_submission_twophase as phases
TinyBaseline = phases.TinyBaseline
ROOT = predict.ROOT


def historical(name):
    archive = ROOT/'runs/submission_packages/e6_s0.zip'
    if archive.is_file():
        with zipfile.ZipFile(archive) as z:source=z.read('submission/'+name+'.py').decode()
    else:
        source=subprocess.check_output(['git','show','a3c67ad:submission/'+name+'.py'],cwd=ROOT,text=True)
    module=types.ModuleType('old_submission_'+name);module.__file__=str(ROOT/'submission'/(name+'.py'))
    exec(compile(source,module.__file__,'exec'),module.__dict__)
    return module


class TTABaseline(TinyBaseline):
    draft_tta='d4'
    def forward(self,image):
        return baseline.draft_features(self.encoder,self.probe,image,'d4')


class SubmissionTTATests(unittest.TestCase):
    def fixture(self):
        case=phases.TwoPhaseTests('test_two_phase_single_pass_and_road_masks_exact')
        case.setUp();self.addCleanup(case.doCleanups)
        return case

    def test_all_d4_inverse_and_research_accumulation_are_exact(self):
        image=torch.randn(1,3,7,11)
        encoder=nn.Conv2d(3,4,1);probe=nn.Conv2d(4,1,1)
        for code in range(8):
            self.assertTrue(torch.equal(image,baseline.d4_transform(baseline.d4_transform(image,code),code,inverse=True)))
        calls=[]
        handle=encoder.register_forward_hook(lambda *args:calls.append(True))
        f,y=baseline.draft_features(encoder,probe,image,'d4');handle.remove()
        self.assertEqual(len(calls),8)
        with torch.no_grad():
            original=probe(encoder(image)).float()
            expected=average_d4_logits(lambda view:probe(encoder(view)),image,original)
        self.assertTrue(torch.equal(f,encoder(image)))
        self.assertTrue(torch.equal(y,expected))

    def test_identity_model_tta_equals_original_logits(self):
        image=torch.arange(35,dtype=torch.float32).reshape(1,1,5,7)
        _,answer=baseline.draft_features(nn.Identity(),nn.Identity(),image,'d4')
        self.assertTrue(torch.equal(answer,image))

    def test_float32_cache_roundtrip_rejects_quantization(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'runs') as directory:
            path=Path(directory)/'draft.npy';x=torch.randn(1,1,7,11)
            predict.save_cached_draft(path,x)
            self.assertTrue(torch.equal(x,predict.load_cached_draft(path,torch.device('cpu'),x.shape)))
            np.save(path,x.numpy().astype(np.float16))
            with self.assertRaises(ValueError):predict.load_cached_draft(path,torch.device('cpu'),x.shape)

    def test_none_matches_old_package_probability_mask_and_trace_bytes(self):
        case=self.fixture();old=historical('predict')
        for module,name in [(old,'old'),(predict,'new')]:
            with patch.object(module,'load_baseline',side_effect=lambda *args:TinyBaseline()),contextlib.redirect_stdout(io.StringIO()):
                module.main(case.common+['--output',str(case.root/name),'--save-trace'])
        for folder,suffix in [('probabilities','npy'),('road_masks','png'),('masks','png'),('trace/k0','npy'),('trace/k1','npy'),('trace/k2','npy')]:
            self.assertEqual((case.root/'old'/folder/('tile.'+suffix)).read_bytes(),
                             (case.root/'new'/folder/('tile.'+suffix)).read_bytes())
        a,b=[json.loads((case.root/n/'run.json').read_text())for n in ['old','new']]
        self.assertEqual(set(a),set(b));self.assertEqual(a['cache_bytes'],b['cache_bytes'])

    def test_tta_single_and_two_phase_are_identical_and_cache_has_logits(self):
        case=self.fixture();reports=[]
        for name,extra in [('two',['--keep-cache']),('one',['--single-pass'])]:
            with patch.object(predict,'load_baseline',side_effect=lambda *args:TTABaseline()),contextlib.redirect_stdout(io.StringIO()):
                reports.append(predict.main(case.common+['--output',str(case.root/name)]+extra))
        for folder,suffix in [('probabilities','npy'),('road_masks','png')]:
            self.assertEqual((case.root/'two'/folder/('tile.'+suffix)).read_bytes(),(case.root/'one'/folder/('tile.'+suffix)).read_bytes())
        caches=list((case.root/'cache').glob('looproad-features-*'));self.assertEqual(len(caches),1)
        self.assertEqual(len(list(caches[0].glob('*_draft.npy'))),1)
        self.assertEqual(np.load(caches[0]/'00000000_draft.npy').dtype,np.float32)
        self.assertEqual(reports[0]['draft_tta'],'d4')
        self.assertEqual(reports[0]['cache_bytes'],sum(p.stat().st_size for p in caches[0].iterdir()))

    def test_metadata_tta_loads_and_invalid_value_is_rejected(self):
        from safetensors.torch import save_file
        from looproad.models.linear_probe import LinearProbe
        # The public loader has1024 input channels; test its metadata validation without a real encoder.
        head=LinearProbe(1024,head_type='bn_linear')
        with tempfile.TemporaryDirectory(dir=ROOT/'runs') as directory:
            path=Path(directory)/'baseline.safetensors'
            save_file(head.state_dict(),str(path),metadata={'head':'bn_linear','draft_tta':'d4'})
            self.assertEqual(baseline.load_probe(path).draft_tta,'d4')
            save_file(head.state_dict(),str(path),metadata={'head':'bn_linear','draft_tta':'invalid'})
            with self.assertRaises(ValueError):baseline.load_probe(path)

    def test_precision_bands_and_nonfinite_rejection(self):
        self.assertEqual(acceptance.precision_status([0,1e-5]),'pass')
        self.assertEqual(acceptance.precision_status([1.00001e-5]),'manual')
        self.assertEqual(acceptance.precision_status([1e-4]),'manual')
        self.assertEqual(acceptance.precision_status([1.00001e-4]),'fail')
        with self.assertRaises(ValueError):acceptance.precision_status([0,float('nan')])

    def test_acceptance_import_is_cuda_free(self):
        program="""
import builtins
from unittest.mock import patch
import torch
original=builtins.__import__
def guard(name,*args,**kwargs):
    if name.startswith('torch'):raise AssertionError(name)
    return original(name,*args,**kwargs)
with patch.object(builtins,'__import__',side_effect=guard):
    from scripts import submission_tta_acceptance
    assert submission_tta_acceptance.precision_status([0])=='pass'
assert not torch.cuda.is_initialized()
"""
        r=subprocess.run([__import__('sys').executable,'-c',program],cwd=ROOT,capture_output=True,text=True,timeout=30)
        self.assertEqual(r.returncode,0,r.stderr)

    def test_tta_export_records_training_provenance_without_training_state(self):
        from scripts.export_submission import export_weights
        from submission.model import build_refiner, DEFAULT_CONFIG
        from looproad.models.draft_head import ConvUpDraftHead
        model=build_refiner(1024);head=ConvUpDraftHead(1024,1)
        with tempfile.TemporaryDirectory(dir=ROOT/'runs') as directory:
            root=Path(directory)
            torch.save(dict(state_dict=model.state_dict(),epoch=2,
                            config=dict(DEFAULT_CONFIG,seed=1,train_include_valsel=True,fixed_epoch=2)),root/'model.pt')
            torch.save(dict(state_dict=head.state_dict(),epoch=6,head='conv_up',draft_layers='last',
                            encoder='dinov3_vitl16_web',pos_weight=4),root/'head.pt')
            with contextlib.redirect_stdout(io.StringIO()):
                export_weights(root/'model.pt',root/'head.pt',root/'export',draft_tta='d4')
            a=acceptance.metadata(root/'export/model.safetensors')
            b=acceptance.metadata(root/'export/baseline.safetensors')
            self.assertEqual(a['draft_tta'],b['draft_tta'])
            self.assertEqual(a['draft_tta'],'d4');self.assertEqual(a['training_data'],'Train + Val-sel')
            self.assertEqual(a['epoch_protocol'],'fixed epoch 2')
            self.assertNotIn('optimizer',a);self.assertNotIn('rng',a)

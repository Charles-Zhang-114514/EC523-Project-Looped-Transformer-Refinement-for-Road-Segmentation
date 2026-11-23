"""Packaging rejects broken deployment values before creating any ZIP."""
import contextlib
import io
import shutil
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from scripts import package_submission as packaging
FIXTURE_FILES = (
    'requirements.txt', 'submission/README.md', 'submission/encoder_sha256.json',
    'submission/model.safetensors', 'submission/baseline.safetensors',
    'submission/encoder/LICENSE.md', 'submission/__init__.py',
    'src/looproad/__init__.py')


class PackageReadmeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=packaging.ROOT/'runs')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.repo = self.root/'repo'
        for name in FIXTURE_FILES:
            path = self.repo/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('# fixture\n')
        shutil.copyfile(packaging.ROOT/'submission/encoder_sha256.json',
                        self.repo/'submission/encoder_sha256.json')
        fence = chr(96)*3
        self.readme = self.repo/'submission/README.md'
        self.readme.write_text('# Quick start\n\n'+fence+'bash\n'
            'python submission/fetch_encoder.py --from-dir "<SCC_ENCODER_DIR>"\n'
            'python submission/fetch_encoder.py --from-url "<ENCODER_ZIP_URL>"\n'
            'for k in 1 2 4; do\n  echo "$k"\ndone\n'+fence+'\n\n'
            +packaging.MAINTAINER_HEADING+'\n\n'+fence+'bash\n'
            'python scripts/package_submission.py --scc-encoder-dir "<SCC_ENCODER_DIR>" --encoder-url "<ENCODER_ZIP_URL>"\n'
            +fence+'\n')
        self.scc = '/shared/submission_encoder'
        self.url = 'https://example.invalid/encoder.zip?confirm=t'

    def build(self, name, **kwargs):
        with patch.object(packaging, 'ROOT', self.repo), contextlib.redirect_stdout(io.StringIO()):
            return packaging.package(self.root/name, self.repo/'submission/encoder',
                                     no_encoder=True, **kwargs)

    def test_extra_url_quote_rejected_without_archive_or_payload(self):
        for index, suffix in enumerate(['"', "'", '\\"']):
            name = 'bad'+str(index)
            with self.assertRaisesRegex(ValueError, 'quote'):
                self.build(name, scc_encoder_dir=self.scc, encoder_url=self.url+suffix)
            self.assertFalse((self.root/(name+'.zip')).exists())
            self.assertFalse((self.root/name).exists())

    def test_normal_package_checks_shell_and_preserves_maintainer_examples(self):
        original = self.readme.read_text()
        archive = self.build('good', scc_encoder_dir=self.scc, encoder_url=self.url)
        with zipfile.ZipFile(archive) as z:
            self.assertIsNone(z.testzip())
            text = z.read('submission/README.md').decode()
        quick, maintainer = packaging.readme_sections(text)
        self.assertNotIn('<SCC_ENCODER_DIR>', quick)
        self.assertNotIn('<ENCODER_ZIP_URL>', quick)
        self.assertIn(self.scc, quick)
        self.assertIn(self.url, quick)
        self.assertNotIn('""', text)
        self.assertEqual(maintainer, packaging.readme_sections(original)[1])
        report = packaging.validate_packaged_readme(text, self.readme, scc_encoder_dir=self.scc)
        self.assertEqual(report['shell_blocks_checked'], 1)
        self.assertEqual(self.readme.read_text(), original)

    def test_missing_value_rejected_without_zip(self):
        with self.assertRaisesRegex(ValueError, 'placeholder'):
            self.build('missing', encoder_url=self.url)
        self.assertFalse((self.root/'missing.zip').exists())

    def test_unclosed_shell_quote_rejected_without_zip(self):
        self.readme.write_text(self.readme.read_text().replace('echo "$k"', 'echo "$k'))
        with self.assertRaisesRegex(ValueError, 'bash -n'):
            self.build('syntax', scc_encoder_dir=self.scc, encoder_url=self.url)
        self.assertFalse((self.root/'syntax.zip').exists())

    def test_consecutive_quotes_and_modified_maintenance_are_rejected(self):
        text = packaging.render_readme(self.readme, scc_encoder_dir=self.scc,
                                       encoder_url=self.url).decode()
        with self.assertRaisesRegex(ValueError, 'consecutive'):
            packaging.validate_packaged_readme(text.replace('echo "$k"', 'echo ""'),
                                               self.readme, scc_encoder_dir=self.scc)
        with self.assertRaisesRegex(ValueError, 'maintainer'):
            packaging.validate_packaged_readme(text.replace('<ENCODER_ZIP_URL>', 'changed'),
                                               self.readme, scc_encoder_dir=self.scc)

    def test_real_template_exposes_a_clean_direct_download_url(self):
        import re
        url='https://drive.usercontent.google.com/download?id=fixture&export=download&confirm=t'
        template=packaging.ROOT/'submission/README.md'
        rendered=packaging.render_readme(template,scc_encoder_dir=self.scc,encoder_url=url).decode()
        # Match the existing acceptance reader without modifying runtime code.
        found=re.search(r'https://drive[.]usercontent[.]google[.]com/[^\s<>]+',rendered)
        self.assertIsNotNone(found)
        self.assertEqual(found[0],url)
        audit=packaging.validate_packaged_readme(rendered,template,scc_encoder_dir=self.scc)
        self.assertGreater(audit['shell_blocks_checked'],0)

#!/usr/bin/env python3
"""Create a standalone, dereferenced inference directory and ZIP allowlist.

Nothing is installed or downloaded. Raw data, developer environments, course
code, training checkpoints and runtime outputs can never enter the allowlist.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from submission.fetch_encoder import EXPECTED_SHA256, REPO_ID, REVISION, verify_encoder

ENCODER_FILES = ('config.json', 'preprocessor_config.json', 'model.safetensors')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def payload_files(encoder_dir, *, no_encoder=False, encoder_only=False, weight_sources=None, conv_draft=False, inference_only=False):
    """Select sources explicitly; never recursively copy a working directory."""
    if no_encoder and encoder_only:
        raise ValueError('--no-encoder and --encoder-only are mutually exclusive')
    encoder_dir = Path(encoder_dir)
    selected = {Path('requirements.txt'): ROOT/'requirements.txt',
                Path('submission/README.md'): ROOT/'submission/README.md',
                Path('submission/encoder_sha256.json'): ROOT/'submission/encoder_sha256.json'}
    manifest = json.loads((ROOT/'submission/encoder_sha256.json').read_text())
    if manifest != dict(repo_id=REPO_ID, revision=REVISION, sha256=EXPECTED_SHA256):
        raise ValueError('Encoder SHA-256 manifest does not match the pinned fetch script')
    for directory in (ROOT/'submission', ROOT/'src/looproad'):
        paths = directory.glob('*.py') if directory.name == 'submission' else directory.rglob('*.py')
        for path in paths:
            if '__pycache__' not in path.parts:
                # Preserve the 23-file Midway payload: training-only additions
                # are not inference dependencies. A1-i adds exactly one module.
                if inference_only and path.relative_to(ROOT).as_posix() not in {
                        'submission/__init__.py','submission/baseline.py','submission/model.py','submission/predict.py','submission/fetch_encoder.py',
                        'src/looproad/__init__.py','src/looproad/data/__init__.py','src/looproad/data/road_dataset.py',
                        'src/looproad/encoders/__init__.py','src/looproad/encoders/huggingface.py','src/looproad/encoders/resnet.py',
                        'src/looproad/eval/__init__.py','src/looproad/eval/structured_errors.py',
                        'src/looproad/models/__init__.py','src/looproad/models/linear_probe.py','src/looproad/models/refiner.py',
                        'src/looproad/models/draft_head.py','src/looproad/models/detail_features.py','src/looproad/train/__init__.py'}:
                    continue
                if path.name in ('augmentation.py', 'refiner_losses.py'):
                    continue
                if path.name == 'draft_head.py' and not conv_draft:
                    continue
                selected[path.relative_to(ROOT)] = path
    for name in ('model.safetensors', 'baseline.safetensors'):
        selected[Path('submission')/name] = (weight_sources or {}).get(name, ROOT/'submission'/name)
    if not no_encoder:
        verify_encoder(encoder_dir, use_cache=False, write_cache=False)
        for name in ENCODER_FILES:
            selected[Path('submission/encoder')/name] = encoder_dir/name
    licenses = [encoder_dir/'LICENSE.md']
    for path in licenses:
        selected[Path('submission/encoder')/path.name] = path
    if encoder_only:
        selected = {Path(name): encoder_dir/name for name in (*ENCODER_FILES, 'LICENSE.md')}
    for relative, source in selected.items():
        roots = (*ENCODER_FILES, 'LICENSE.md') if encoder_only else ('submission', 'src', 'requirements.txt')
        if relative.is_absolute() or '..' in relative.parts or relative.parts[0] not in roots:
            raise ValueError('Unsafe package member')
        if not source.is_file():
            raise FileNotFoundError(f'Missing package file: {relative}')
        if source.suffix in ('.py', '.md', '.txt', '.json') or source.name.upper().startswith('LICENSE'):
            # Reject personal account IDs and cluster/home absolute paths.
            text = source.read_text(encoding='utf-8')
            account = os.environ.get('USER', '')
            personal_account = (account not in ('', 'root', 'nobody') and
                                re.search(r'\b'+re.escape(account)+r'\b', text))
            if personal_account or re.search(r'/(?:project[a-z]+|usr\d+|home)/', text):
                raise ValueError(f'Personal path/account found in package text: {relative}')
    return dict(sorted(selected.items())), licenses


MAINTAINER_HEADING = '## Build the small submission and separate encoder ZIP'
DEPLOYMENT_PLACEHOLDERS = ('<SCC_ENCODER_DIR>', '<ENCODER_ZIP_URL>')


def readme_sections(text):
    """Treat everything before the maintainer build section as reader-facing."""
    head, separator, tail = text.partition(MAINTAINER_HEADING)
    return head, separator + tail


def validate_deployment_values(scc_encoder_dir, encoder_url):
    """Values are inserted inside existing shell double quotes, never escaped."""
    for label, value in (('--scc-encoder-dir', scc_encoder_dir), ('--encoder-url', encoder_url)):
        if value is not None and any(character in value for character in ('"', "'", chr(96), '$', '\n', '\r', '\\')):
            raise ValueError(f'{label} contains a quote, escape or shell substitution')
    if encoder_url is not None:
        from urllib.parse import urlsplit
        parts = urlsplit(encoder_url)
        if (any(character.isspace() for character in encoder_url)
                or parts.scheme not in ('https', 'http', 'file')
                or (parts.scheme != 'file' and not parts.netloc)
                or (parts.scheme == 'file' and not parts.path)):
            raise ValueError('--encoder-url must be a single unquoted download URL')


def validate_packaged_readme(content, source, *, scc_encoder_dir=None):
    """Reject bad rendered instructions before a ZIP or output tree is created."""
    text = content.decode('utf-8') if isinstance(content, bytes) else content
    quick, maintainer = readme_sections(text)
    _, original_maintainer = readme_sections(source.read_text(encoding='utf-8'))
    if maintainer != original_maintainer:
        raise ValueError('The maintainer packaging section must remain byte-for-byte unchanged')
    if any(token in quick for token in DEPLOYMENT_PLACEHOLDERS):
        raise ValueError('Quick start contains an unresolved encoder placeholder')
    if '""' in text:
        raise ValueError('README contains consecutive double quotes')
    fence = chr(96) * 3
    blocks = re.findall(r'^'+fence+r'(?:bash|sh|shell)[ \t]*\n(.*?)^'+fence+r'[ \t]*$', quick, re.MULTILINE | re.DOTALL)
    for index, command_block in enumerate(blocks, 1):
        # Whole blocks preserve for/if/heredoc and line-continuation context.
        # bash parses every command without executing any of them.
        result = subprocess.run(['bash', '-n'], input=command_block, text=True,
                                capture_output=True, timeout=10)
        if result.returncode:
            raise ValueError(f'Quick start shell block {index} fails bash -n: {result.stderr.strip()}')
    if '# Quick start' in quick and not blocks:
        raise ValueError('Quick start has no validated shell commands')
    scanned = quick.replace(scc_encoder_dir, '<AUTHORIZED_SCC_SOURCE>', 1) if scc_encoder_dir else quick
    scanned += maintainer
    account = os.environ.get('USER', '')
    if (re.search(r'/(?:project[a-z]+|usr\d+|home)/', scanned)
            or (account not in ('', 'root', 'nobody') and re.search(r'\b'+re.escape(account)+r'\b', scanned))):
        raise ValueError('Unexpected personal path/account outside the authorized SCC source')
    return dict(shell_blocks_checked=len(blocks), maintainer_unchanged=True,
                quick_start_placeholders=False, consecutive_double_quotes=False)


def render_readme(source, *, scc_encoder_dir=None, encoder_url=None):
    """Fill only Quick start; preserve maintenance examples and the template."""
    validate_deployment_values(scc_encoder_dir, encoder_url)
    replacements = dict(zip(DEPLOYMENT_PLACEHOLDERS, (scc_encoder_dir, encoder_url)))
    quick, maintainer = readme_sections(source.read_text(encoding='utf-8'))
    quick = re.sub(r'<SCC_ENCODER_DIR>|<ENCODER_ZIP_URL>',
                   lambda match: replacements[match[0]] if replacements[match[0]] is not None else match[0], quick)
    return (quick + maintainer).encode('utf-8')


def _package(out, encoder_dir, *, no_encoder=False, encoder_only=False,
             scc_encoder_dir=None, encoder_url=None, weight_sources=None, variant=None):
    out = Path(out).resolve()
    if out.is_relative_to(ROOT):
        if not out.is_relative_to(ROOT/'runs'):
            raise ValueError('--out must be outside the repository or under ignored runs/')
        ignored = subprocess.run(['git', 'check-ignore', str(out.relative_to(ROOT))], cwd=ROOT, capture_output=True)
        if ignored.returncode:
            raise ValueError('Output under runs/ must be ignored by git')
    archive = Path(str(out)+'.zip')
    if out.exists() or archive.exists():
        raise FileExistsError('Choose a new package output directory and ZIP filename')
    files, licenses = payload_files(encoder_dir, no_encoder=no_encoder, encoder_only=encoder_only,
                                   weight_sources=weight_sources, conv_draft=bool(variant and variant['head'] == 'conv_up'),
                                   inference_only=bool(variant and variant.get('draft_tta')=='d4'))
    readme_path = Path('submission/README.md')
    readme = (render_readme(files[readme_path], scc_encoder_dir=scc_encoder_dir, encoder_url=encoder_url)
              if readme_path in files else None)
    if readme is not None and variant:
        # Only this distributed copy receives the selected package identity.
        text = readme.decode('utf-8')
        banner = (f"\n## Selected weights in this package\n\n"
                  f"Draft head: **{variant['head']}**; draft epoch: {variant['draft_epoch']}. "
                  f"Refiner: v2 seed {variant['seed']}, epoch {variant['refiner_epoch']}. "
                  "For conv_up, only the final DINOv3 layer is used (A1-i). "
                  "The default Midway configuration documented below is historical; "
                  "this identity describes the supplied safetensors.\n\n"
                  "out_k1/road_masks/, out_k2/road_masks/ and out_k4/road_masks/ "
                  "contain masks after exactly 1, 2 and 4 refinement rounds.\n")
        if variant.get('draft_tta') == 'd4':
            banner += (f"\nDraft TTA: **d4** (eight aligned float32 logits averaged). "
                       f"Refiner training data: **{variant['training_data']}**; "
                       f"epoch protocol: **{variant['epoch_protocol']}**. "
                       "D4 augmentation and draft corruption are training-only; "
                       "the inference refiner has no detail head and no delta bound.\n")
        readme = text.replace('# Quick start\n', '# Quick start\n' + banner, 1).encode('utf-8')
    if readme is not None:
        audit = validate_packaged_readme(readme, files[readme_path], scc_encoder_dir=scc_encoder_dir)
        print('README_CHECK ' + json.dumps(audit, sort_keys=True), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    size = sum(source.stat().st_size for source in files.values())
    if readme is not None:
        size += len(readme) - files[readme_path].stat().st_size
    if shutil.disk_usage(out.parent).free < 2*size + 100*1024**2:
        raise OSError('Insufficient disk space for the copied payload and ZIP')
    out.mkdir()
    for relative, source in files.items():
        destination = out/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source.resolve(strict=True), destination)
        if relative == readme_path:
            destination.write_bytes(readme)
            expected = hashlib.sha256(readme).hexdigest()
        else:
            expected = digest(source)
        destination.chmod(0o644)
        # Stable ZIP metadata: no developer paths, permissions or timestamps.
        os.utime(destination, (1577836800, 1577836800))
        if destination.is_symlink() or digest(destination) != expected:
            raise ValueError(f'Copy verification failed: {relative}')
        print(f'FILE {relative.as_posix()} bytes={destination.stat().st_size} sha256={digest(destination)}', flush=True)
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zipped:
        for relative in files:
            zipped.write(out/relative, arcname=relative.as_posix())
    with zipfile.ZipFile(archive) as zipped:
        for item in zipped.infolist():
            relative = Path(item.filename)
            if not stat.S_ISREG(item.external_attr >> 16) or relative not in files:
                raise ValueError('ZIP contains a symlink or non-allowlisted entry')
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('ZIP contains an unsafe path')
    if no_encoder and archive.stat().st_size >= 95*1024**2:
        archive.unlink()
        raise ValueError('Small submission ZIP must be strictly below 95 MiB')
    print('LICENSE ' + (','.join(p.name for p in licenses) if licenses else 'No local LICENSE file; subject to the DINOv3 License'), flush=True)
    print(f'ZIP {archive.name} bytes={archive.stat().st_size} sha256={digest(archive)} files={len(files)} payload_bytes={size}', flush=True)
    return archive


def package(out, encoder_dir, *, no_encoder=False, encoder_only=False,
            scc_encoder_dir=None, encoder_url=None, probe_checkpoint=None, refiner_checkpoint=None, draft_tta="none"):
    """Default uses untouched Midway exports; opt-in checkpoints export privately."""
    validate_deployment_values(scc_encoder_dir, encoder_url)
    options = dict(no_encoder=no_encoder, encoder_only=encoder_only,
                   scc_encoder_dir=scc_encoder_dir, encoder_url=encoder_url)
    if draft_tta not in ('none','d4'):
        raise ValueError('Unsupported draft TTA')
    if draft_tta != 'none' and (probe_checkpoint is None or refiner_checkpoint is None):
        raise ValueError('TTA packaging requires explicit draft/refiner checkpoints')
    if probe_checkpoint is None and refiner_checkpoint is None:
        return _package(out, encoder_dir, **options)
    if encoder_only:
        raise ValueError('Checkpoint selection does not apply to --encoder-only')
    destination = Path(out).resolve()
    if destination.is_relative_to(ROOT) and not destination.is_relative_to(ROOT/'runs'):
        raise ValueError('--out must be outside the repository or under ignored runs/')
    if destination.exists() or Path(str(destination)+'.zip').exists():
        raise FileExistsError('Choose a new package output directory and ZIP filename')
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Lazy imports keep default packaging usable without importing torch.
    from scripts.export_submission import export_weights
    from safetensors import safe_open
    probe_checkpoint = probe_checkpoint or ROOT/'runs/linear_probe/checkpoints/dinov3_vitl16_web_bn_posw4.pt'
    refiner_checkpoint = refiner_checkpoint or ROOT/'runs/exp/e0_v2_s0/best.pt'
    with tempfile.TemporaryDirectory(prefix='submission-export-', dir=destination.parent) as directory:
        export_weights(refiner_checkpoint, probe_checkpoint, directory, **({"draft_tta":draft_tta} if draft_tta!="none" else {}))
        weights = {name: Path(directory)/name for name in ('model.safetensors', 'baseline.safetensors')}
        with safe_open(str(weights['baseline.safetensors']), framework='pt', device='cpu') as reader:
            draft = reader.metadata()
        with safe_open(str(weights['model.safetensors']), framework='pt', device='cpu') as reader:
            refiner = reader.metadata()
        variant = dict(head=draft['head'], draft_epoch=draft.get('source_epoch', 'unknown'),
                       seed=refiner['source_seed'], refiner_epoch=refiner['source_epoch'])
        if draft_tta == 'd4':
            variant.update(draft_tta=draft_tta,training_data=refiner['training_data'],epoch_protocol=refiner['epoch_protocol'])
        return _package(out, encoder_dir, **options, weight_sources=weights, variant=variant)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--encoder-dir', type=Path, default=ROOT/'submission/encoder')
    parser.add_argument('--scc-encoder-dir', help='Replace the SCC directory placeholder only in the packaged README')
    parser.add_argument('--encoder-url', help='Replace the encoder ZIP URL placeholder only in the packaged README')
    parser.add_argument('--probe-checkpoint', type=Path, help='Export this trusted draft checkpoint for this package only')
    parser.add_argument('--refiner-checkpoint', type=Path, help='Export this trusted refiner checkpoint for this package only')
    parser.add_argument('--draft-tta', choices=('none','d4'), default='none')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--no-encoder', action='store_true', help='Small Gradescope ZIP, excluding all three encoder files')
    mode.add_argument('--encoder-only', action='store_true', help='Separate ZIP of three encoder files and LICENSE.md')
    args = parser.parse_args()
    package(args.out, args.encoder_dir, no_encoder=args.no_encoder, encoder_only=args.encoder_only,
            scc_encoder_dir=args.scc_encoder_dir, encoder_url=args.encoder_url,
            probe_checkpoint=args.probe_checkpoint, refiner_checkpoint=args.refiner_checkpoint, draft_tta=args.draft_tta)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Compile the existing Section 2 drafts without including template placeholders."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import append_once, digest, directory, now, write


# docs/writing/paper-writing-rules.md: no "95% CI [a, b]"-style intervals and no \texttt (or other monospace) in the paper.
FORBIDDEN = re.compile(r'\\texttt|\\tt\b|\\verb|\\begin\{verbatim\}|\bCI\b|\[\s*\$?[-+−]?\s*\d+(\.\d+)?\s*,\s*\$?[-+−]?\s*\d')


def check_writing_rules():
    """Raise if any manuscript source (template excluded) breaks the hard writing rules."""
    hits = []
    for path in [ROOT / 'paper/draft-preview.tex', *sorted((ROOT / 'paper/drafts').glob('*.tex'))]:
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if not line.lstrip().startswith('%') and FORBIDDEN.search(line):
                hits.append(f'{path.relative_to(ROOT)}:{number}: {line.strip()[:80]}')
    if hits:
        raise ValueError('Writing rules violated (docs/writing/paper-writing-rules.md):\n' + '\n'.join(hits))


# Rule 4 (style of the writing reference): no run-in \paragraph headings and no question-style section titles.
STYLE_FORBIDDEN = re.compile(r'\\paragraph\{|\\(sub)*section\*?\{[^}]*\?\}')


def check_style_rules():
    """Raise if a chapter draft uses run-in paragraph headings or a question as a section title."""
    hits = []
    for path in sorted((ROOT / 'paper/drafts').glob('*.tex')):
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if not line.lstrip().startswith('%') and STYLE_FORBIDDEN.search(line):
                hits.append(f'{path.relative_to(ROOT)}:{number}: {line.strip()[:80]}')
    if hits:
        raise ValueError('Style rules violated (docs/writing/paper-writing-rules.md, rule 4):\n' + '\n'.join(hits))


PANEL_LABEL = re.compile(r'^[a-z](\s*[,–-]\s*[a-z])*$')


def parenthetical_review():
    """Rule 3 is a soft rule: list every parenthetical except panel labels for manual review; never fails."""
    found = []
    for path in sorted((ROOT / 'paper/drafts').glob('*.tex')):
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if line.lstrip().startswith('%'):
                continue
            for inner in re.findall(r'\(([^()]*)\)', line):
                if not PANEL_LABEL.match(inner.strip()):
                    found.append(f'{path.relative_to(ROOT)}:{number}: ({inner.strip()[:60]})')
    return found


def compile_preview(out=None):
    tag = datetime.now().strftime('%Y%m%d-%H%M%S') + '-paper-draft-preview-' + uuid.uuid4().hex[:6]
    topic = directory(ROOT / 'outputs/experiments/debug/paper-build',
        '# Paper builds\n\nEach dated directory contains a draft compilation, source hashes, logs, status and PDF. These are document previews, not experimental measurements.')
    append_once(topic.parent / 'README.md', '- [paper-build/](paper-build/README.md): manuscript compilation and layout checks.')
    if out is None:
        out = topic / tag
        out.mkdir()
    else:
        out = out.resolve()
        tag = out.name
    logs = directory(ROOT / 'outputs/logs/other/debug',
        '# Other debug logs\n\nDated document-build and setup logs; no subdirectories. Names contain the unique build identifier.')
    append_once(logs.parent / 'README.md', '- [debug/](debug/README.md): document compilation and setup checks.')
    tmp = directory(ROOT / 'outputs/tmp/debug' / tag,
        '# TeX auxiliary files\n\nRegenerable aux/fls/output files for this build. The retained PDF and checks are in the matching paper-build archive. No subdirectories.')
    append_once(tmp.parent / 'README.md', f'- [{tag}/]({tag}/README.md): manuscript build auxiliary files.')
    results = directory(out / 'results',
        '# Compiled document\n\n[draft-preview.pdf](draft-preview.pdf) is the compiled chapter excerpt; [draft-preview.txt](draft-preview.txt) is extracted text for validation. No subdirectories; future exports belong here.')
    run = json.loads((out / 'run.json').read_text()) if (out / 'run.json').exists() else {}
    launch = datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:6]
    prefix = logs / (tag + '.' + launch)
    command = ['pdflatex', '-no-shell-escape', '-interaction=nonstopmode', '-halt-on-error',
        '-file-line-error', '-recorder', '-output-directory=' + str(tmp), '-jobname=draft-preview', 'draft-preview.tex']
    inputs = [ROOT / name for name in ['paper/draft-preview.tex', 'paper/drafts/preliminaries-2.1-2.2.tex',
        'paper/drafts/preliminaries-2.3-2.4.tex', 'paper/drafts/method-3.tex', 'paper/template/acl.sty',
        'paper/figures/fig1-pilot1-image-ablation.pdf', 'paper/figures/fig2-pilot2-acceptance-progress.pdf',
        'paper/figures/fig3-token-sources.pdf', 'paper/figures/fig4-history-and-window.pdf']]
    inputs.append(Path(__file__).resolve())
    run.update(run_tag=tag, run_type='debug', launch_id=launch, purpose='Compile Sections 2-3 with Figures 1-4 in the supplied ACL style.',
        state='running', started_at=now(), command=command, cwd=str(ROOT / 'paper'), tmp=str(tmp),
        source_hashes={str(p.relative_to(ROOT)): digest(p) for p in inputs},
        logs={**run.get('logs', {}), 'launcher': str(prefix) + '.launcher.log', 'status': str(prefix) + '.status'},
        budget={'gpu_count': 0, 'new_model_calls': 0, 'maximum_latex_passes': 3},
        scope='Sections 2 (Preliminaries) and 3 (method); other sections are not yet written.')
    write(out / 'run.json', run)
    (out / 'README.md').write_text('# ' + tag + '\n\n' + run['purpose'] + '\n\n'
        '[Run](run.json), [summary](summary.json), [compiled PDF and text](results/README.md). Source files remain under paper/; temporary files and logs are linked in run.json.\n')
    append_once(topic / 'README.md', f'- [{tag}/]({tag}/README.md): ACL chapter preview.')
    rel = out.relative_to(ROOT / 'outputs')
    append_once(ROOT / 'outputs/README.md', f'### debug: paper-build `{tag}`\n\nManuscript preview; no model calls. '
        f'[run]({rel}/run.json), [summary]({rel}/summary.json), [PDF]({rel}/results/draft-preview.pdf), '
        f'[log]({Path(run["logs"]["launcher"]).relative_to(ROOT / "outputs")}), '
        f'[status]({Path(run["logs"]["status"]).relative_to(ROOT / "outputs")}).')
    env = os.environ.copy()
    env['TEXINPUTS'] = str(ROOT / 'paper/template') + os.pathsep + env.get('TEXINPUTS', '')
    code, details = 1, {}
    try:
        with Path(run['logs']['launcher']).open('x') as log:
            log.write(json.dumps({'started_at': run['started_at'], 'command': command, 'cwd': run['cwd']}) + '\n')
            log.flush()
            check_writing_rules()
            check_style_rules()
            previous_aux = None
            for iteration in range(1, 4):
                log.write(f'\nLaTeX pass {iteration}\n'); log.flush()
                proc = subprocess.run(command, cwd=run['cwd'], env=env, stdout=log, stderr=subprocess.STDOUT)
                tex_log = tmp / 'draft-preview.log'
                if tex_log.exists():
                    shutil.copyfile(tex_log, str(prefix) + f'.pass{iteration}.tex.log')
                if proc.returncode:
                    raise RuntimeError(f'pdflatex pass {iteration} exited {proc.returncode}; see launcher log')
                aux = (tmp / 'draft-preview.aux').read_bytes()
                if iteration >= 2 and aux == previous_aux:
                    break
                previous_aux = aux
            final_log = tex_log.read_text(errors='replace')
            if re.search(r'undefined references|Reference .+ undefined|Citation .+ undefined|LaTeX Error|Missing character:', final_log):
                raise RuntimeError('Unresolved references, missing glyphs, or LaTeX errors remain')
            pdf = results / 'draft-preview.pdf'
            if pdf.exists():
                raise FileExistsError('Refusing to replace archived PDF: ' + str(pdf))
            shutil.copyfile(tmp / 'draft-preview.pdf', pdf)
            info = subprocess.check_output(['pdfinfo', str(pdf)], text=True)
            subprocess.run(['pdftotext', '-layout', str(pdf), str(results / 'draft-preview.txt')], check=True)
            text = (results / 'draft-preview.txt').read_text()
            for expected in ['2.1', '2.2', '2.3', '2.4', 'Figure 1:', 'Figure 2:', 'Figure 3:', 'Figure 4:',
                    'General Drafters Gain Less', 'Multimodal Drafters Also Degrade', 'Visual Content and Growing History',
                    'From Accelerating Generation', 'Drafting for Interaction']:
                if expected not in text:
                    raise ValueError('Expected content absent from PDF: ' + expected)
            if '??' in text or '<YOUR' in text:
                raise ValueError('Unexpected reference/template placeholders in PDF')
            details = {'pages': int(re.search(r'^Pages:\s+(\d+)', info, re.M).group(1)), 'latex_passes': iteration,
                'writing_rules_checked': True, 'style_rules_checked': True, 'parentheticals_to_review': parenthetical_review(),
                'pdf': str(pdf), 'pdf_sha256': digest(pdf), 'warnings': re.findall(r'^.*(?:Warning|Overfull|Underfull).*$', final_log, re.M),
                'source_files_unchanged': all(digest(ROOT / p) == sha for p, sha in run['source_hashes'].items())}
            if not details['source_files_unchanged']:
                raise ValueError('Source changed during compilation')
            shutil.copyfile(pdf, ROOT / 'paper/drafts/current-draft.pdf')
            code = 0
    except Exception as exc:
        traceback.print_exc()
        details['error'] = str(exc)
    finally:
        finished = now()
        write(out / 'summary.json', {'run_tag': tag, 'run_type': 'debug', 'state': 'completed' if code == 0 else 'failed',
            'exit_code': code, 'check_passed': code == 0, 'finished_at': finished, 'logs': run['logs'], **details})
        with Path(run['logs']['status']).open('x') as status:
            status.write(f'exit_code={code}\nfinished_at={finished}\n')
    print(json.dumps({'run_dir': str(out), 'exit_code': code, **details}, ensure_ascii=False), flush=True)
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, help='Use an already prepared build directory.')
    raise SystemExit(compile_preview(parser.parse_args().run_dir))

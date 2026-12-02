#!/usr/bin/env python3
"""Compile and audit the full ReTurn ACL manuscript (9.0-page main body + back matter + Appendices A-D)."""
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

# Hard writing rules (docs/writing/paper-writing-rules.md + reusable LaTeX/typography spec):
# - Zero \texttt / \tt / \verb / verbatim / \textsc / straight quotes
# - Zero "95% CI [a, b]" or CI intervals
# - Zero internal C1/C2/C3 codes
FORBIDDEN = re.compile(
    r'\\(texttt|verb|textsc)\b|\{\\tt\b|\\begin\{verbatim\}|\bCI\b|\bC[123]\b|'
    r'\[\s*\$?[-+−]?\s*\d+(\.\d+)?\s*,\s*\$?[-+−]?\s*\d|"'
)

STYLE_FORBIDDEN = re.compile(r'\\paragraph\*?\{|\\(sub)*section\*?\{[^}]*\?\}')
PANEL_LABEL = re.compile(r'^[a-z](\s*[,–-]\s*[a-z])*$')


def strip_comment(line: str) -> str:
    out = []
    i = 0
    while i < len(line):
        if line[i] == '%' and (i == 0 or line[i - 1] != '\\'):
            break
        out.append(line[i])
        i += 1
    return ''.join(out)


def check_writing_rules():
    """Raise if any manuscript source (template excluded) breaks hard writing or typography rules."""
    hits = []
    for path in [ROOT / 'paper/draft-preview.tex', *sorted((ROOT / 'paper/drafts').glob('*.tex'))]:
        for number, raw in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
            line = strip_comment(raw)
            if line.strip() and FORBIDDEN.search(line):
                hits.append(f'{path.relative_to(ROOT)}:{number}: {line.strip()[:90]}')
    if hits:
        raise ValueError('Writing rules violated:\n' + '\n'.join(hits))


def check_style_rules():
    """Raise if a chapter draft uses run-in paragraph headings or a question as a section title."""
    hits = []
    for path in sorted((ROOT / 'paper/drafts').glob('*.tex')):
        for number, raw in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
            line = strip_comment(raw)
            if line.strip() and STYLE_FORBIDDEN.search(line):
                hits.append(f'{path.relative_to(ROOT)}:{number}: {line.strip()[:90]}')
    if hits:
        raise ValueError('Style rules violated:\n' + '\n'.join(hits))


def parenthetical_review():
    """List prose parentheticals outside panel labels, math, and TeX commands for review."""
    found = []
    cmd_re = re.compile(
        r'\\(?:cite[a-zA-Z*]*|eqref|ref|label|begin|end|section\*?|subsection\*?|emph|textbf|method|vspace|hspace)\*?\{[^}]*\}'
    )
    for path in sorted((ROOT / 'paper/drafts').glob('*.tex')):
        clean = '\n'.join(strip_comment(l) for l in path.read_text(encoding='utf-8').splitlines())
        clean = re.sub(r'\\begin\{(equation\*?|align\*?|table\*?|figure\*?|longtable)\}.*?\\end\{\1\}', '', clean, flags=re.S)
        clean = re.sub(r'(?<!\\)\$.*?(?<!\\)\$', '', clean, flags=re.S)
        clean = cmd_re.sub('', clean)
        clean = re.sub(r'\\cmidrule\([^)]*\)', '', clean)
        for inner in re.findall(r'\(([^()]*)\)', clean):
            if not PANEL_LABEL.match(inner.strip()):
                found.append(f'{path.relative_to(ROOT)}: ({inner.strip()[:60]})')
    return found


def compile_preview(out=None):
    tag = datetime.now().strftime('%Y%m%d-%H%M%S') + '-paper-full-manuscript-' + uuid.uuid4().hex[:6]
    topic = directory(
        ROOT / 'outputs/experiments/debug/paper-build',
        '# Paper builds\n\nEach dated directory contains a full ACL manuscript compilation, source hashes, logs, status and PDF.',
    )
    append_once(topic.parent / 'README.md', '- [paper-build/](paper-build/README.md): manuscript compilation and layout checks.')
    if out is None:
        out = topic / tag
        out.mkdir()
    else:
        out = out.resolve()
        tag = out.name
    logs = directory(
        ROOT / 'outputs/logs/other/debug',
        '# Other debug logs\n\nDated document-build and setup logs; no subdirectories. Names contain the unique build identifier.',
    )
    append_once(logs.parent / 'README.md', '- [debug/](debug/README.md): document compilation and setup checks.')
    tmp = directory(
        ROOT / 'outputs/tmp/debug' / tag,
        '# TeX auxiliary files\n\nRegenerable aux/bbl/blg/fls/log files for this build. No subdirectories.',
    )
    append_once(tmp.parent / 'README.md', f'- [{tag}/]({tag}/README.md): manuscript build auxiliary files.')
    results = directory(
        out / 'results',
        '# Compiled document\n\n[draft-preview.pdf](draft-preview.pdf) is the full compiled ACL preprint; [draft-preview.txt](draft-preview.txt) is extracted text.',
    )
    run = json.loads((out / 'run.json').read_text()) if (out / 'run.json').exists() else {}
    launch = datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:6]
    prefix = logs / (tag + '.' + launch)
    command = [
        'pdflatex',
        '-no-shell-escape',
        '-interaction=nonstopmode',
        '-halt-on-error',
        '-file-line-error',
        '-recorder',
        '-output-directory=' + str(tmp),
        '-jobname=draft-preview',
        'draft-preview.tex',
    ]
    inputs = [
        ROOT / 'paper/draft-preview.tex',
        ROOT / 'paper/main.tex',
        ROOT / 'paper/references.bib',
        ROOT / 'paper/template/acl.sty',
        ROOT / 'paper/template/acl_natbib.bst',
        *sorted((ROOT / 'paper/drafts').glob('*.tex')),
        *[
            ROOT / f'paper/figures/{fn}'
            for fn in [
                'fig1-speedup-erosion.pdf',
                'fig2-dual-bottleneck.pdf',
                'fig3-dilution-and-gaps.pdf',
                'fig4-feature-shift.pdf',
                'fig5-method-overview.pdf',
                'fig6-turn-curve-return.pdf',
                'fig7-rectifier-depth-lobo.pdf',
                'fig8-qwen35-horizon.pdf',
                'fig-b1-image-ablation.pdf',
                'fig-b2-window-ablation.pdf',
                'fig-d1-extra-turn-curves.pdf',
            ]
        ],
        Path(__file__).resolve(),
    ]
    run.update(
        run_tag=tag,
        run_type='debug',
        launch_id=launch,
        purpose='Compile and verify the complete 9.0-page ReTurn ACL manuscript + References + Appendices A-D.',
        state='running',
        started_at=now(),
        command=command,
        cwd=str(ROOT / 'paper'),
        tmp=str(tmp),
        source_hashes={str(p.relative_to(ROOT)): digest(p) for p in inputs},
        logs={**run.get('logs', {}), 'launcher': str(prefix) + '.launcher.log', 'status': str(prefix) + '.status'},
        budget={'gpu_count': 0, 'new_model_calls': 0, 'maximum_latex_passes': 4},
        scope='Full manuscript: Abstract, Sections 1-6 (<=9.0 pages), Limitations, Ethics, References, Appendices A-D.',
    )
    write(out / 'run.json', run)
    (out / 'README.md').write_text(
        '# ' + tag + '\n\n' + run['purpose'] + '\n\n'
        '[Run](run.json), [summary](summary.json), [compiled PDF and text](results/README.md). Source files remain under paper/.\n'
    )
    append_once(topic / 'README.md', f'- [{tag}/]({tag}/README.md): full ReTurn ACL manuscript build.')
    rel = out.relative_to(ROOT / 'outputs')
    append_once(
        ROOT / 'outputs/README.md',
        f'### debug: paper-build `{tag}`\n\nFull ACL manuscript build (9.0p main body + back matter + Appendices A-D); no model calls. '
        f'[run]({rel}/run.json), [summary]({rel}/summary.json), [PDF]({rel}/results/draft-preview.pdf), '
        f'[log]({Path(run["logs"]["launcher"]).relative_to(ROOT / "outputs")}), '
        f'[status]({Path(run["logs"]["status"]).relative_to(ROOT / "outputs")}).',
    )
    env = os.environ.copy()
    env['TEXINPUTS'] = str(ROOT / 'paper') + os.pathsep + str(ROOT / 'paper/template') + os.pathsep + env.get('TEXINPUTS', '')
    env['BSTINPUTS'] = str(ROOT / 'paper') + os.pathsep + str(ROOT / 'paper/template') + os.pathsep + env.get('BSTINPUTS', '')
    env['BIBINPUTS'] = str(ROOT / 'paper') + os.pathsep + env.get('BIBINPUTS', '')
    code, details = 1, {}
    try:
        with Path(run['logs']['launcher']).open('x') as log:
            log.write(json.dumps({'started_at': run['started_at'], 'command': command, 'cwd': run['cwd']}) + '\n')
            log.flush()
            check_writing_rules()
            check_style_rules()
            # Pass 1: pdflatex
            log.write('\nLaTeX pass 1\n')
            log.flush()
            proc = subprocess.run(command, cwd=run['cwd'], env=env, stdout=log, stderr=subprocess.STDOUT)
            shutil.copyfile(tmp / 'draft-preview.log', str(prefix) + '.pass1.tex.log')
            if proc.returncode:
                raise RuntimeError(f'pdflatex pass 1 exited {proc.returncode}')
            # BibTeX pass
            log.write('\nBibTeX pass\n')
            log.flush()
            bib_proc = subprocess.run(['bibtex', 'draft-preview'], cwd=str(tmp), env=env, stdout=log, stderr=subprocess.STDOUT)
            shutil.copyfile(tmp / 'draft-preview.blg', str(prefix) + '.bibtex.log')
            if bib_proc.returncode:
                raise RuntimeError(f'bibtex exited {bib_proc.returncode}')
            # Passes 2, 3 & 4: pdflatex
            for iteration in (2, 3, 4):
                log.write(f'\nLaTeX pass {iteration}\n')
                log.flush()
                proc = subprocess.run(command, cwd=run['cwd'], env=env, stdout=log, stderr=subprocess.STDOUT)
                shutil.copyfile(tmp / 'draft-preview.log', str(prefix) + f'.pass{iteration}.tex.log')
                if proc.returncode:
                    raise RuntimeError(f'pdflatex pass {iteration} exited {proc.returncode}')
            final_log = (tmp / 'draft-preview.log').read_text(errors='replace')
            blg_log = (tmp / 'draft-preview.blg').read_text(errors='replace')
            if re.search(r'undefined references|Reference .+ undefined|Citation .+ undefined|LaTeX Error|Missing character:', final_log):
                raise RuntimeError('Unresolved references, missing glyphs, or LaTeX errors remain')
            if 'Warning--' in blg_log:
                raise RuntimeError('BibTeX warnings remain:\n' + blg_log)
            aux_txt = (tmp / 'draft-preview.aux').read_text(errors='replace')
            m_conc = re.search(r'\\newlabel\{sec:conclusion\}\{\{[^}]*\}\{(\d+)\}', aux_txt)
            conc_page = int(m_conc.group(1)) if m_conc else -1
            p10_txt = subprocess.check_output(['pdftotext', '-f', '10', '-l', '10', str(tmp / 'draft-preview.pdf'), '-'], text=True)
            if conc_page != 9 or not p10_txt.lstrip().startswith('Limitations'):
                raise RuntimeError(f'Main body page budget violated: sec:conclusion page={conc_page}, p10_head={p10_txt[:80]!r}')
            pdf = results / 'draft-preview.pdf'
            if pdf.exists():
                raise FileExistsError('Refusing to replace archived PDF: ' + str(pdf))
            shutil.copyfile(tmp / 'draft-preview.pdf', pdf)
            info = subprocess.check_output(['pdfinfo', str(pdf)], text=True)
            subprocess.run(['pdftotext', '-layout', str(pdf), str(results / 'draft-preview.txt')], check=True)
            text = (results / 'draft-preview.txt').read_text()
            norm_text = re.sub(r'\s+', ' ', text)
            for expected in [
                'Abstract',
                '1 Introduction',
                'Turn-Aware Context Compaction',
                'Visually Gated Feature Rectification',
                '4 Experiments',
                '5 Related Work',
                '6 Conclusion',
                'Limitations',
                'Ethics and Artifact Use Statement',
                'References',
                'Table B.1:',
                'Table C.1:',
                'Figure D.1:',
                'Table D.4:',
            ]:
                if expected not in norm_text:
                    raise ValueError('Expected content absent from PDF: ' + expected)
            if '??' in text or '<YOUR' in text:
                raise ValueError('Unexpected reference/template placeholders in PDF')
            details = {
                'pages': int(re.search(r'^Pages:\s+(\d+)', info, re.M).group(1)),
                'main_body_end_page': conc_page,
                'latex_passes': 4,
                'bibtex_warnings': 0,
                'writing_rules_checked': True,
                'style_rules_checked': True,
                'parentheticals_to_review': parenthetical_review(),
                'pdf': str(pdf),
                'pdf_sha256': digest(pdf),
                'warnings': re.findall(r'^.*(?:Warning|Overfull|Underfull).*$', final_log, re.M),
                'source_files_unchanged': all(digest(ROOT / p) == sha for p, sha in run['source_hashes'].items()),
            }
            if not details['source_files_unchanged']:
                raise ValueError('Source changed during compilation')
            shutil.copyfile(pdf, ROOT / 'paper/drafts/current-draft.pdf')
            shutil.copyfile(pdf, ROOT / 'paper/ReTurn-ACL-preprint.pdf')
            code = 0
    except Exception as exc:
        traceback.print_exc()
        details['error'] = str(exc)
    finally:
        finished = now()
        write(
            out / 'summary.json',
            {
                'run_tag': tag,
                'run_type': 'debug',
                'state': 'completed' if code == 0 else 'failed',
                'exit_code': code,
                'check_passed': code == 0,
                'finished_at': finished,
                'logs': run['logs'],
                **details,
            },
        )
        with Path(run['logs']['status']).open('x') as status:
            status.write(f'exit_code={code}\nfinished_at={finished}\n')
    print(json.dumps({'run_dir': str(out), 'exit_code': code, **details}, ensure_ascii=False), flush=True)
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, help='Use an already prepared build directory.')
    raise SystemExit(compile_preview(parser.parse_args().run_dir))

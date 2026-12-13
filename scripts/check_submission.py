"""
Pre-submission check for the manuscript (.docx). Prints a report. Fix every FAIL.
WARN items need a look but may be fine.

python scripts/check_submission.py --docx manuscript.docx [--abs-min 100 --abs-max 150]
Set --abs-min and --abs-max from the target journal's page.
"""
import argparse, re, sys
from docx import Document

MUST_NOT = {
    'Simulated': 'title or text signals a toy setting', ' versus ': 'use "and" or "compared with"', ' vs ': 'use "compared with"',
    'significant': 'give the test result instead', 'SUPERVISOR-EMAIL': 'placeholder left in',
    'Interdisciplinary Laboratory': 'affiliation must be the department only',
    'receive no learning signal': 'old defect sentence', 'NOT STATED': 'unfilled field', 'TBD': 'unfilled field',
    'XX': 'unfilled number', '[x]': 'unfilled bracket', '[N]': 'unfilled bracket', '[K]': 'unfilled bracket',
    '[n]': 'unfilled bracket', '[k]': 'unfilled bracket', '[p]': 'unfilled bracket', '[t]': 'unfilled bracket',
    '[T]': 'unfilled bracket', '[m]': 'unfilled bracket', 'Supplementary Material': 'call it Online Resource',
    'BBER': 'internal name', 'BSG': 'internal name', 'BTR': 'internal name', 'CAN-DO': 'internal name',
}
US_UK = {'optimization': 'optimisation', 'utilization': 'utilisation', 'behavior': 'behaviour', 'modeling': 'modelling',
         'analyze': 'analyse', 'normalized': 'normalised', 'center': 'centre', 'labeled': 'labelled'}
SECTIONS = ['Statements and Declarations', 'Funding', 'Competing interests', 'Data availability',
            'Code availability', 'Author contributions']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--docx', required=True)
    ap.add_argument('--abs-min', type=int, default=100)
    ap.add_argument('--abs-max', type=int, default=150)
    a = ap.parse_args()
    d = Document(a.docx)
    paras = [p.text.strip() for p in d.paragraphs]
    cells = [c.text for t in d.tables for r in t.rows for c in r.cells]
    full = '\n'.join(paras + cells)
    fails = warns = 0

    def fail(m):
        nonlocal fails; fails += 1; print('FAIL ', m)

    def warn(m):
        nonlocal warns; warns += 1; print('WARN ', m)

    for s, why in MUST_NOT.items():
        n = full.lower().count(s.lower()) if s.islower() or s.startswith(' ') else full.count(s)
        if n:
            fail(f'"{s.strip()}" x{n}: {why}')

    # abstract
    try:
        i = next(k for k, p in enumerate(paras) if re.match(r'^Abstract\b', p, re.I))
        body = paras[i][8:].strip() or paras[i + 1]
        w = len(body.split())
        (fail if not a.abs_min <= w <= a.abs_max else print)(f'abstract words = {w} (limit {a.abs_min}-{a.abs_max})')
    except StopIteration:
        fail('no paragraph starting with "Abstract"')

    kw = next((p for p in paras if re.match(r'^Keywords?\b', p, re.I)), None)
    if kw:
        n = len([k for k in re.split(r'[·;,]', re.sub(r'^Keywords?\s*:?', '', kw, flags=re.I)) if k.strip()])
        (fail if not 4 <= n <= 6 else print)(f'keywords = {n} (4-6)')
    else:
        fail('no Keywords line')

    for s in SECTIONS:
        if not any(p.lower().startswith(s.lower()) for p in paras):
            fail(f'missing heading or label: {s}')

    if 'Online Resource' not in full:
        warn('no "Online Resource" citation in the text')

    # citations [n] vs reference list
    cited = set()
    for m in re.finditer(r'\[(\d+(?:\s*[-–,]\s*\d+)*)\]', full):
        for part in re.split(r',', m.group(1)):
            if re.search(r'[-–]', part):
                x, y = [int(v) for v in re.split(r'[-–]', part)]
                cited.update(range(x, y + 1))
            else:
                cited.add(int(part))
    try:
        r0 = next(k for k, p in enumerate(paras) if re.match(r'^(References|Bibliography)$', p, re.I))
        refs = [p for p in paras[r0 + 1:] if p]
        nref = len(refs)
        print(f'references = {nref}, numbers cited = {len(cited)}')
        miss = sorted(set(range(1, nref + 1)) - cited)
        if miss:
            fail(f'references never cited: {miss}')
        extra = sorted(c for c in cited if c > nref)
        if extra:
            fail(f'cited numbers with no reference: {extra}')
        nodoi = [k + 1 for k, p in enumerate(refs) if 'doi' not in p.lower()]
        if nodoi:
            warn(f'references without a DOI (check each one exists): {nodoi}')
    except StopIteration:
        fail('no "References" heading')

    figs = [int(x) for x in re.findall(r'Fig\.?\s*(\d+)', full)]
    if figs and sorted(set(figs)) != list(range(1, max(figs) + 1)):
        fail(f'figure numbers not continuous: {sorted(set(figs))}')

    for us, uk in US_UK.items():
        if re.search(rf'\b{us}', full, re.I):
            warn(f'US spelling "{us}" (use "{uk}")')
    semi = full.count(';')
    if semi:
        warn(f'{semi} semicolon(s)')
    if '—' in full:
        warn('em dash present')
    long = [s for s in re.split(r'(?<=[.!?])\s+', ' '.join(paras)) if len(s.split()) > 25]
    if long:
        warn(f'{len(long)} sentence(s) over 25 words')

    print(f'\n{fails} FAIL, {warns} WARN')
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()

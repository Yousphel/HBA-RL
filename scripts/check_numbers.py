"""
Every number in the manuscript must come from an output file.

Lists numbers in the manuscript (.docx) that no output file contains at the
same precision. Years, section, table, figure and reference numbers are skipped.

python scripts/check_numbers.py --docx manuscript.docx --outputs outputs results tables
Exit code 1 if any number is unmatched. Fix or remove each one, then rerun.
"""
import argparse, os, re, sys
from docx import Document

NUM = re.compile(r'(?<![\w.])[-−]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])[-−]?\d+(?:\.\d+)?')
SKIP_BEFORE = re.compile(r'(Table|Fig\.?|Figure|Section|Eq\.?|Equation|Online Resource|Step|ABL-|v|n\s*=|N\s*=)\s*$', re.I)


def doc_text(path):
    d = Document(path)
    paras = [p.text for p in d.paragraphs]
    for t in d.tables:
        for row in t.rows:
            for cell in row.cells:
                paras.append(cell.text)
    out = []
    for p in paras:
        if re.match(r'^\s*(References|Bibliography)\s*$', p):
            break
        out.append(p)
    return out


def norm(s):
    return s.replace('−', '-').replace(',', '')


def output_values(dirs):
    vals = set()
    for d in dirs:
        for root, _, files in os.walk(d):
            for f in files:
                if f.lower().endswith(('.csv', '.json', '.txt', '.md', '.tex', '.log')):
                    try:
                        txt = open(os.path.join(root, f), errors='ignore').read()
                    except OSError:
                        continue
                    for m in NUM.findall(txt):
                        try:
                            vals.add(float(norm(m)))
                        except ValueError:
                            pass
    return vals


def matched(token, vals):
    s = norm(token)
    x = float(s)
    dec = len(s.split('.')[1]) if '.' in s else 0
    for v in vals:
        for cand in (v, v * 100, v / 100):          # proportion vs percent
            if round(cand, dec) == round(x, dec) or round(-cand, dec) == round(x, dec):
                return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--docx', required=True)
    ap.add_argument('--outputs', nargs='+', required=True)
    ap.add_argument('--min-abs', type=float, default=10, help='integers below this are not checked')
    a = ap.parse_args()
    vals = output_values(a.outputs)
    bad = []
    for i, p in enumerate(doc_text(a.docx)):
        for m in NUM.finditer(p):
            tok = m.group(0)
            x = float(norm(tok))
            if '.' not in tok and (abs(x) < a.min_abs or 1900 <= x <= 2100):
                continue
            if SKIP_BEFORE.search(p[: m.start()]) or re.match(r'^\s*\]', p[m.end():]) or p[max(0, m.start() - 1)] == '[':
                continue
            if not matched(tok, vals):
                bad.append((i, tok, p[max(0, m.start() - 40): m.end() + 30].replace('\n', ' ')))
    for i, tok, ctx in bad:
        print(f'para {i:>4}  {tok:>12}  ...{ctx}...')
    print(f'\n{len(bad)} number(s) not found in the outputs.')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()

"""Count data rows per table in VizieR asu-tsv output. Usage: python -I vizrows.py file.tsv [-v]"""
import sys

def parse(path):
    counts, rows, cur, state = {}, {}, None, 0
    for l in open(path, errors='replace').read().split('\n'):
        if l.startswith('#Table'):
            cur = l.split('\t')[1].rstrip(':'); counts[cur] = 0; rows[cur] = []; state = 0; continue
        if cur is None or l.startswith('#'):
            continue
        if not l.strip():
            state = 0 if state == 3 else state; continue
        if state < 3:  # header, units, dashes
            if state == 0: rows[cur].append(l)
            state += 1; continue
        counts[cur] += 1; rows[cur].append(l)
    return counts, rows

if __name__ == '__main__':
    c, r = parse(sys.argv[1])
    print(len(c), 'tables listed; last =', list(c)[-1] if c else None)
    for k, v in c.items():
        if v:
            print(f'{k}\t{v}')
            if '-v' in sys.argv:
                for l in r[k]: print('    ', l[:400])

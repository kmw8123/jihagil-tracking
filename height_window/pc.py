"""Extract only aggregate, non-identifying checks from this cycle's three local PC audits."""
import hashlib
import sys
from pathlib import Path
import json
from collections import Counter

HERE = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text('utf8'))


def extract(root):
    stamps = {}

    def audit(f):
        path = root / f
        stamps[f] = hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        return read(path)

    prev = read(HERE / '../map_filter/conflict.json')['candidate']
    pc = audit('particle-budget/result.json')
    if not pc['synthetic'] or pc['fieldVerified'] or pc['traceUsed'] != 61619:
        raise ValueError('Simulator scope')
    rows = {}
    for name in ('vector', 'optical', 'joint', 'plus', 'minus'):
        p, q = pc['previous']['all'][name], pc['candidate']['all'][name]
        if prev[name] != {k: p[k] for k in prev[name]}:
            raise ValueError('Previous replay')
        metrics = pc['audit']['all'][name]
        rows[name] = {k: int(metrics[k]) for k in ('old_changeWhileClosed', 'new_changeWhileClosed',
            'old_changeBeforeFirst', 'new_changeBeforeFirst', 'new_over750', 'new_stopChanged',
            'newBetterThanPrevious', 'newWorseThanPrevious')}
        for group, data in [('previous', p), ('current', q)]:
            rows[name][group] = {k: int(data[k]) for k in prev[name]}
    optical = pc['audit']['all']['optical']
    causes = {k: int(optical[k]) for k in ('old_vectorWithin', 'old_physicalLimit', 'old_engineLimit')}
    details = audit('particle-budget/doksan/summary.json')['menus']
    shift = [int(d['c']['hit5'] - d['b']['hit5']) for d in details]
    failure = {k: int(details[1]['loss'][k]) for k in ('blocked', 'sameLevel', 'sameHeight', 'bothOutside')}
    summary = audit('landing-audit/summary.json')
    landing = {k: int(summary[k]) for k in ('stations', 'menus', 'steps')}
    landing.update({k: int(summary['modes']['visible'][k]) for k in
                    ('opposed', 'flat', 'markedStations', 'opposedEdges', 'cause_inside',
                     'cause_knownBM1', 'cause_unassigned')})
    checks = Counter()
    for name in ('candidate', 'extra'):
        block = audit('landing-audit/' + name + '.json')
        if not block['synthetic'] or block['measured']:
            raise ValueError('Not a map-only replay')
        for row in block['rows'].values():
            checks.update({k: int(row[k]) for k in ('menus', 'arrived', 'affected', 'points', 'unknown',
                        'opposed', 'kept', 'added', 'removed', 'inside', 'insideKept', 'changedAtEnds')})
    step = audit('stepfree-proof/checks.json')['stations'][0]
    edges = [c for q in step['experiments'] for c in q['cases']]
    accessible = dict(controls=len(step['controls']), passed=sum(v['ok'] for v in step['controls']),
        unresolved=len(step['pending']), originsRejected=sum(not c['ok'] for c in edges),
        partialPassed=sum(c['ok'] for c in edges))
    return dict(files=stamps, synthetic=True, fieldVerified=False, deployed=False,
                movement=rows, causes=causes, motionPass=bool(pc['accept']),
                doksan=dict(delta=shift, secondLoss=failure), network=landing, recheck=checks,
                pyeongtaekJije=accessible)


if __name__ == '__main__':
    out = extract(Path(sys.argv[1]))
    path = HERE / 'pc.json'
    if path.exists():
        if out != read(path):
            raise ValueError('Different PC evidence')
    else:
        with path.open('x', encoding='utf8', newline='\n') as f:
            f.write(json.dumps(out, indent=2, allow_nan=False) + '\n')
    print(out['network'], out['recheck'], out['pyeongtaekJije'])

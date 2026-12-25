"""Check retained aggregate report and code digests without opening participant records."""
from pathlib import Path
from hashlib import sha256
import json

HERE = Path(__file__).resolve().parent


def verify():
    report = json.loads((HERE / 'train.json').read_text('utf8'))
    for rel, expected in report['code'].items():
        text = (HERE / rel).read_text('utf8')
        assert sha256(text.encode()).hexdigest() == expected
    groups, distance = report['groups'], report['distance']
    assert len(groups) == 6 and sum(v['sessions'] for v in groups.values()) == 73
    assert distance['all']['base']['persons10']['total'] == 8
    for k in groups:
        n = groups[k]['totals']
        assert all(0 <= v <= n['valid'] for v in n.values())
        assert n['both'] <= min(n['widerOver'], n['edge'])
        assert n['fullEdge'] <= min(n['edge'], n['full4s'])
    for k, results in distance.items():
        assert len(results) == 8
        for name, scores in results.items():
            for sec in ('5', '10', '30'):
                row = scores[sec]
                assert row['walks'] == (73 if k == 'all' else groups[k]['sessions'])
                assert 0 <= row['within3'] <= row['within5'] <= row['n'] - row['missing']
                for key in ('walks', 'n', 'missing', 'scored', 'unlabelled'):
                    assert row[key] == results['base'][sec][key]
            stat = scores['persons10']
            assert stat['better'] + stat['worse'] <= stat['total'] <= report['persons'].get(k, 8)
    print('WU train-only aggregate consistency validated.')


if __name__ == '__main__':
    verify()

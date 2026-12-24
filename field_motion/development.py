"""Check interval accounting against an already-open public validation aggregate."""
import json

from . import HERE,source,check
from .intervals import Book,verify

OUT = HERE/'development.json'


def stamp():
    return source('development.py ../walk_graph/predict.py ../walk_graph/stream-external.json '
                  '../walk_graph/results-external.json ../route_transfer/site17.py '
                  '../route_transfer/evaluate.py ../heldout_sources/ipin2017.py')


def validate(doc):
    check(doc['source']==stamp() and doc['reference']=='ipin2017_validation'
          and doc['tracker']=='walk_graph.graph','연구용 입력이 다릅니다.')
    res = doc['result']
    verify(res)
    published = json.loads((HERE.parent/'walk_graph/results-external.json').read_text('utf8'))
    control = published['values']['graph']['scores']
    a,g = res['all'],res['groups']
    check(a['n']==control['references']==607 and a['pass5']==control['pass5']==357
          and a['pass3']==control['pass3']==240 and a['missing']==control['no_fix']==2
          and a['horizontal_miss']==control['wrong_xy_only']==178 and res['sessions']==9
          and a['pass5']+a['horizontal_miss']==control['floor_count']==535
          and g['context']['change']['n']==control['level_changes']==39
          and g['context']['change']['pass5']==control['changes_joint']==10
          and a==g['mode']['unknown']==g['facility']['unknown'],'기존 개발 분모와 다릅니다.')


def main():
    from route_transfer.evaluate import truth
    from walk_graph import predict as wp
    stamp_before = stamp()
    index = wp.ready('external')
    expected = {'CAR':3,'UJITI':2,'UJIUB':4}
    check({s:wp.count(s) for s in wp.sites('external')}==expected,'개발 자료 한정입니다.')
    frozen = [(s,i,wp.load('external',s,i,index)) for s in expected for i in range(expected[s])]
    book = Book()
    for s,i,w in frozen:
        book.add(w['t'],w['graph'],truth(s,i),w['origin'])
    doc = dict(source=stamp_before,reference='ipin2017_validation',tracker='walk_graph.graph',
               result=book.finish())
    validate(doc)
    if OUT.exists():
        check(doc==json.loads(OUT.read_text('utf8')),'출력이 바뀌었습니다.')
    else:
        with OUT.open('x',encoding='utf8',newline='\n') as f:
            json.dump(doc,f,indent=2,allow_nan=False)
            f.write('\n')
    print(doc['result']['all'])


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()

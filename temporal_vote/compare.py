"""Paired joint scores and interchange of correct/incorrect screens at the same level."""
from collections import Counter
from corridor_posterior import evaluate as ev
from . import combine,check,save,read,stamp


def compare(paths):
    data=list(paths)
    result=ev.compare(data)
    # Out of the observed first post-level-change markers, how many newly pass?
    # Group views use the same floors and missing indicators by construction.
    paired={k:Counter() for k in combine.ARMS}
    for s,i,d,views in data:
        y=ev.ev.truth(s,i)
        previous=None
        for k in combine.ARMS:
            e=ev.ev.evaluate(d['t'],views[k],y,d['origin'])
            t=e[:,2]==1
            valid=e[:,1]==1
            hit=valid&(e[:,0]<=5.)
            if previous is None:
                previous=hit
            paired[k].update(count=int(t.sum()),floor=int((valid&t).sum()),
                 hit=int((hit&t).sum()),gain=int((hit&~previous&t).sum()),loss=int((previous&~hit&t).sum()))
    return dict(result=result,transitions=paired)


def main():
    src=combine.version()|stamp('joint-freeze.json compare.py ../corridor_posterior/evaluate.py '
        '../route_transfer/evaluate.py ../tracking/evaluate.py ../yaw_anchor/evaluate.py '
        '../floor_atlas/conditional.py ../signal_match/score.py')
    doc=compare(combine.frozen())
    r=doc['result']
    ev.report('external',r)
    a=r['groups']['all']['previous']
    prev=read('../level_online/aggregate')['groups']['all']['online']
    for old,new in [('floor','floor'),('joint5','pass5'),('joint3','pass3')]:
        check(a[new]==prev[old]['new'],'Online control')
    print(doc['transitions'])
    save('combined',dict(source=src,**doc))


if __name__=='__main__':
    main()

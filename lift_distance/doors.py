"""Reuse sealed app geometry; export height-gap aggregates only."""
from pathlib import Path
from subprocess import run as invoke
import sys,json
from lift_inertial import review,run
from lift_inertial.signals import require

HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/'lift_context'

def main(app):
    path=PRIOR/'geometry.mjs'
    base=review.read(PRIOR/'precision.json')
    require(review.stamp(path)==base['source']['geometry.mjs'],'Geometry version')
    source=path.read_text('utf8').replace("'pc-stepfree'","'pc-stepfree-plus'")
    source=source.replace('if(drift)out.radii={}', 'const gaps={}')
    source=source.replace('if(drift)checkDrift(links,out.radii,rounded,rounded?misses:null)','')
    before='const match=resolveLanding(options,d)'
    require(source.count(before)==1,'Unexpected geometry source')
    source=source.replace(before,before+"""
      if(!match){
        const gap=Math.min(...options.filter(c=>c.to.floor!==link.to.floor&&
          Math.sign(c.to.point[1]-c.from.point[1])===d).map(c=>
          Math.abs((c.to.point[1]-c.from.point[1])-(link.to.point[1]-link.from.point[1]))))
        assert.ok(Number.isFinite(gap))
        const mm=Math.round(1000*gap)
        const record=gaps[st.id]??={}
        record[mm]=(record[mm]??0)+1
      }
    """)
    source=source[:source.index(' console.log(out.count')]+"""
 console.log(JSON.stringify({gaps,engine:out.engine,coverage:out.coverage,links:out.count,totals:out.totals}))
}finally{await app.close()}
"""
    proc=invoke(['node','--experimental-strip-types','--input-type=module','--eval',source,
                 'geometry',str(Path(app).resolve()),'--walk'],cwd=PRIOR,stdout=-1,check=True)
    doc=json.loads(proc.stdout.decode('utf8').splitlines()[-1])
    prior=review.read(PRIOR/'plus-round.json')
    require(doc['totals']==prior['totals'] and doc['engine']==prior['engine'],'Unmatched geometry')
    require(sum(sum(s.values()) for s in doc['gaps'].values())==12,'Incomplete comparison')
    doc.update(units='mm',fieldVerified=False,source=review.stamp(HERE/'doors.py'),
               geometry=review.stamp(path))
    print(doc['gaps'])
    run.save(HERE/'doors.json',doc)

if __name__=='__main__':
    main(sys.argv[1])

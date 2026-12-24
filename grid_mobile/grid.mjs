// Numeric-only joint model trained by route_transfer. The field-score matrices
// are one cross-section of the active floor, in the original survey order.
const finite=Number.isFinite
const f32=Math.fround
function check(ok) { if(!ok) throw new RangeError('Invalid joint score input') }
function vector(v,n){
  check((Array.isArray(v)||ArrayBuffer.isView(v)) && v.length===n)
  for(let i=0;i<n;i++) check(finite(v[i]))
}

// Pairwise NumPy reductions and ties-to-even before single precision.
function sum(a,l,n){
  if(n<8){
    let s=0
    for(let i=l;i<l+n;i++) s+=a[i]
    return s
  }
  if(n>128){
    const k=8*Math.floor(n/16)
    return sum(a,l,k)+sum(a,l+k,n-k)
  }
  const p=new Float64Array(8)
  for(let i=0;i<n-n%8;i++) p[i%8]+=a[l+i]
  let s=((p[0]+p[1])+(p[2]+p[3]))+((p[4]+p[5])+(p[6]+p[7]))
  for(let i=n-n%8;i<n;i++) s+=a[l+i]
  return s
}

export function quantize(x){
  const v=x*10000, k=Math.floor(v)
  const result=f32((v-k===.5 && k%2===0?k:Math.round(v))/10000)
  check(finite(result))
  return result
}

function parse(nodes){
  check(Array.isArray(nodes) && nodes.length>0 && nodes.length<=35)
  const tree=new Array(nodes.length)
  function visit(i){
    check(Number.isInteger(i) && i>=0 && i<nodes.length && tree[i]===undefined)
    const n=nodes[i]
    if(finite(n)) tree[i]=n
    else{
      check(Array.isArray(n) && n.length===4 && Number.isInteger(n[0]) && n[0]>=0 && n[0]<31 && finite(n[1]))
      tree[i]=n.slice()
      visit(n[2]); visit(n[3])
    }
  }
  visit(0)
  for(const node of tree) check(node!==undefined)
  return tree
}

export class JointGrid {
  #trees
  #bias
  constructor(doc){
    check(doc?.kind==='joint' && finite(doc.model?.bias) &&
      Array.isArray(doc.model.trees) && doc.model.trees.length===100)
    this.#trees=Array.from(doc.model.trees,parse)
    this.#bias=doc.model.bias
  }
  predict(x){
    vector(x,31)
    let score=this.#bias
    for(const tree of this.#trees){
      let node=tree[0]
      while(typeof node!=='number') node=tree[f32(x[node[0]])<=node[1]?node[2]:node[3]]
      score+=node
    }
    check(finite(score))
    return score
  }

  // Bank is flattened [x,y,surveyCount,magOK] in metres for each surveyed cell.
  // mats = [score, sm, sr, seen, short, prior, mag, rss], aux = 5 scalars.
  rank(tick,bank,mats,aux,inspect){
    check(Number.isSafeInteger(tick) && tick>=0 && tick%2===0)
    const candidates=[]
    if(bank==null){
      check(mats==null && aux==null)
      return {tick,candidates}
    }
    const n=bank.length/4
    check(Number.isInteger(n) && n>0 && Array.isArray(mats) && mats.length===8)
    vector(bank,n*4)
    vector(aux,5)
    for(const v of mats) vector(v,n)
    const scores=mats[0], work=Float64Array.from(scores)
    const scratch=new Float64Array(n)
    const mean=sum(scores,0,n)/n
    for(let i=0;i<n;i++){
      const d=scores[i]-mean
      scratch[i]=d*d
      check(Number.isInteger(bank[4*i+2]) && bank[4*i+2]>0 &&
        (bank[4*i+3]===1 || bank[4*i+3]===0))
    }
    const sd=Math.max(.1,Math.sqrt(sum(scratch,0,n)/n))
    let first
    for(let j=0;j<Math.min(8,n);j++){
      let k=0
      for(let i=1;i<n;i++) if(work[i]>work[k]) k=i
      const valid=work[k]>-1e6 && aux[1]>0
      const x=bank[4*k], y=bank[4*k+1], chosen=scores[k]
      if(j===0) first=chosen
      const row=mats.map(v=>v[k])
      row.push(...aux,bank[4*k+2],bank[4*k+3],chosen-first,(chosen-mean)/sd,chosen-mean,sd)
      for(let i=0;i<n;i++){
        const dx=bank[4*i]-x, dy=bank[4*i+1]-y
        scratch[i]=dx*dx+dy*dy
        if(scratch[i]<9) work[i]=-1e9
      }
      for(const r2 of [9,36,144]){
        let near=-Infinity,far=-Infinity,hits=0,total=0
        for(let i=0;i<n;i++){
          const close=scratch[i]<=r2
          near=Math.max(near,close?scores[i]:-100)
          far=Math.max(far,close?-100:scores[i])
          if(close){
            total++
            if(scores[i]-chosen>=-1) hits++
          }
        }
        row.push(near-chosen,far-chosen,hits,total)
      }
      const features=Float32Array.from(row,quantize)
      const raw=valid?this.predict(features):0
      const score=f32(Math.min(1,Math.max(0,raw)))
      if(valid) candidates.push([x,y,score])
      if(inspect) inspect({x,y,valid,raw,score,features})
    }
    return {tick,candidates}
  }
}

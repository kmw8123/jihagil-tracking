// Portable confidence head and horizontal display. No network, file access or stored locations.
const N = 112, WIDTH = 120, HEADER = 16 + 4*N, STRIDE = 36;
const finite = (a, n) => a?.length === n && Array.from(a).every(Number.isFinite);
const add = (a,b) => [a[0]+b[0], a[1]+b[1]];
const sub = (a,b) => [a[0]-b[0], a[1]-b[1]];
const mul = (a,k) => [a[0]*k, a[1]*k];
const dot = (a,b) => a[0]*b[0]+a[1]*b[1];
const norm = a => Math.hypot(a[0],a[1]);
const distance = (a,b) => norm(sub(a,b));
const cap = (v,m) => mul(v,Math.min(1,m/Math.max(1e-8,norm(v))));

export class Reliability {
  #roots;
  #table;
  constructor(buffer) {
    if (!(buffer instanceof ArrayBuffer) || buffer.byteLength < HEADER || buffer.byteLength > 8e6)
      throw Error('Invalid model size');
    const table = new DataView(buffer.slice(0));
    const uint = offset => table.getUint32(offset,true);
    const nodes = uint(12);
    if (uint(0)!==0x3147484a || uint(4)!==N || uint(8)!==WIDTH || nodes<N ||
        nodes>200000 || HEADER+nodes*STRIDE!==buffer.byteLength) throw Error('Invalid model header');
    const roots = Array.from({length:N}, (_,j)=>uint(16+4*j));
    if (roots[0]!==0 || roots.some((r,i)=>r>=nodes || (i>0 && r<=roots[i-1])))
      throw Error('Invalid tree roots');
    const depth = new Uint8Array(nodes);
    for (let k=N-1;k>=0;k--) {
      const stop=roots[k+1] ?? nodes;
      for (let i=stop-1;i>=roots[k];i--) {
        const j=HEADER+i*STRIDE, f=table.getInt32(j,true), l=uint(j+4), r=uint(j+8);
        const q=table.getFloat64(j+12,true), a=table.getFloat64(j+20,true), b=table.getFloat64(j+28,true);
        if (![q,a,b].every(Number.isFinite) || f < -1 || f>=WIDTH) throw Error('Invalid model values');
        if (f===-1) {
          if (l!==i || r!==i || a<0 || a>b || b>1 || q!==0) throw Error('Invalid leaf');
        } else {
          if (l<=i || r<=i || l===r || r>=stop || l>=stop || a!==0 || b!==0)
            throw Error('Invalid branch');
          depth[i]=1+Math.max(depth[l],depth[r]);
          if (depth[i]>16) throw Error('Tree is too deep');
        }
      }
    }
    this.#roots=roots;
    this.#table=table;
  }

  predict(x) {
    if (!finite(x,WIDTH)) throw Error('Expected 120 features');
    const table=this.#table;
    let a=0, b=0;
    for (let node of this.#roots) {
      while (true) {
        const j=HEADER+node*STRIDE, f=table.getInt32(j,true);
        if (f===-1) {
          a+=table.getFloat64(j+20,true);
          b+=table.getFloat64(j+28,true);
          break;
        }
        node=table.getUint32(j+(Math.fround(x[f])<=table.getFloat64(j+12,true) ? 4 : 8),true);
      }
    }
    return [a/N,b/N];
  }
}

export class WalkDisplay {
  #model;
  #history=[];
  #time=null;
  #shown=null;
  #offset=[0,0];
  #velocity=[0,0];
  #quality=0;
  #gap=0;
  #age=0;
  #level=null;
  constructor(model) { this.#model=model; }

  #clear() {
    this.#history=[];
    this.#level=null;
    this.#age=0;
    this.#offset=[0,0];
    this.#velocity=[0,0];
    this.#quality=0;
  }

  #features(row) {
    const {base:r, graph:z, near:u, x, y, movement:v, fresh}=row;
    const h=this.#history, prev=h.at(-1);
    const map=prev ? row.map.slice() : [0,0,0,0,0,0];
    const step=norm(v), d=distance(z,u), q=x[3]/Math.max(.001,x[4]);
    const obs=[x[0],x[1],x[2],q,x[3],Math.min(8,d),Math.min(20,distance(z,r)),
               +fresh,step,prev ? Math.min(5,distance(z,prev.z)) : 0];
    const cur={z:z.slice(),u:u.slice(),r:r.slice(),obs,map,
               displacement:prev ? add(prev.displacement,v) : [0,0], arc:prev ? prev.arc+step : 0};
    h.push(cur);
    if (h.length>25) h.shift();
    const features=[...x,...y,d,q,distance(r,u),Math.min(this.#age++,60),step,+fresh];
    const geometry=[...map];
    for (const lag of [2,6,12,24]) {
      const i=Math.max(0,h.length-1-lag), old=h[i];
      const move=sub(cur.displacement,old.displacement);
      const err=name=>distance(sub(cur[name],old[name]),move);
      const mean=key=>cur[key].map((_,k)=>{
        let sum=0;
        for (let j=i;j<h.length;j++) sum+=h[j][key][k];
        return sum/(h.length-i);
      });
      features.push(cur.arc-old.arc,norm(move),err('z'),err('u'),err('r'),
                    distance(z,old.z),distance(r,old.r),distance(sub(r,z),sub(old.r,old.z)),...mean('obs'));
      geometry.push(...mean('map'));
    }
    return features.concat(geometry);
  }

  tick(time,row) {
    if (!Number.isFinite(time) || (this.#time!==null && Math.abs(time-this.#time-.5)>1e-6))
      throw Error('Expected consecutive half seconds');
    if (row===null) {
      this.#clear();
      this.#gap++;
      this.#time=time;
      return null;
    }
    const {base:r,graph:z,near:u,x,y,movement:v,fresh,level,map}=row;
    if (![r,z,u,v].every(p=>finite(p,2)) || ![x,y,map].every(p=>finite(p,6)) ||
        typeof fresh!=='boolean' || !Number.isInteger(level)) throw Error('Invalid input frame');
    if (level!==this.#level) this.#clear();
    this.#level=level;
    const score=this.#model.predict(this.#features(row));
    this.#time=time;
    this.#gap++;
    this.#quality=.7*this.#quality+.3*(.8*score[1]+.2*score[0]);
    if (!this.#shown) this.#shown=r.slice();
    else {
      const gap=distance(z,r), cutoff=gap<=5 ? .48 : gap<=12 ? .56 : .64;
      const gain=Math.min(1,Math.max(0,(Math.min(.8*score[1]+.2*score[0],this.#quality)-cutoff)/.19));
      const target=mul(cap(sub(z,r),45),gain*(gap<=5 ? .44 : .88));
      this.#offset=add(this.#offset,cap(mul(sub(target,this.#offset),.32),.74));
      if (!norm(target) && norm(this.#offset)<.01) this.#offset=[0,0];
      let d=sub(add(r,this.#offset),this.#shown);
      if (norm(this.#offset)>0 && dot(this.#velocity,d)<-.30*norm(this.#velocity)*norm(d) &&
          (norm(v)<.12 || dot(v,d)<.45*norm(v)*norm(d)))
        d=add(add(mul(d,.20),mul(this.#velocity,.33)),mul(v,.30));
      this.#velocity=cap(d,1.5*this.#gap);
      this.#shown=add(this.#shown,this.#velocity);
    }
    this.#gap=0;
    return {position:[...this.#shown,level],score};
  }
}

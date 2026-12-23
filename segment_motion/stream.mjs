// Half-second horizontal correction. A new walk starts at tick zero.
import {network} from './network.mjs';

const WIDTH = 82;
const norm = a => Math.hypot(a[0], a[1]);
const add = (a,b) => [a[0]+b[0], a[1]+b[1]];
const sub = (a,b) => [a[0]-b[0], a[1]-b[1]];
const times = (a,m) => [a[0]*m, a[1]*m];
function bound(a, limit) {
  const d = norm(a);
  return d > limit ? times(a, limit/d) : a;
}

function vector(a, n) {
  if (!(Array.isArray(a) || ArrayBuffer.isView(a)) || a.length !== n)
    throw new TypeError(`Expected a vector of length ${n}`);
  const copy = Array.from(a);
  if (!copy.every(Number.isFinite)) throw new TypeError('Nonfinite tracker input');
  return copy;
}

function proposals(even, z, q) {
  if (!even) {
    if (z !== null || q !== null) throw new TypeError('Odd ticks must have no proposals');
    return null;
  }
  if (!Array.isArray(z) || z.length !== 8) throw new TypeError('Expected eight proposals');
  return {z: Array.from(z, p => vector(p, 2)), q: vector(q, 8)};
}

// The upstream grid supplies float32 scores. Match NumPy's pairwise
// accumulation for an eight-element row before multiplying by metre offsets.
const f = Math.fround;
function total(a) {
  return f(f(f(a[0]+a[1])+f(a[2]+a[3])) + f(f(a[4]+a[5])+f(a[6]+a[7])));
}

function proposalFeatures(row, current, number, vector) {
  if (!row) {
    number(0); number(0); number(0); vector([0,0]); vector([0,0]);
    return;
  }
  const {z, q} = row.grid;
  const shift = sub(sub(current.u, current.view), row.u);
  const weight = q.map(x => f(Math.min(1, Math.max(0, x))));
  const square = weight.map(w => f(w*w));
  const denom = Math.max(f(1e-8), total(square));
  const w = square.map(x => f(x/denom));
  const d = z.map((p,j) => weight[j] > 0 ? add(p, shift) : [0,0]);
  const mean = d.reduce((sum,p,j) => add(sum, times(p,w[j])), [0,0]);
  const best = Math.max(...weight);
  number(best);
  number(d.reduce((sum,p,j) => sum+w[j]*norm(sub(p,mean)), 0));
  number(total(weight));
  vector(mean);
  vector(d[weight.indexOf(best)]);
}

function residual(net, radio, rows, age, tick) {
  if (age < 2) return [0,0];
  const i = rows.length - 1;
  const now = rows[i];
  const past = lag => rows[Math.max(0,i-lag)];
  const base = past(8);
  let axis = sub(now.u,base.u);
  if (norm(axis) <= .5) axis = sub(now.view,base.view);
  if (norm(axis) <= .25) return [0,0];
  const [hx,hy] = times(axis, 1/norm(axis));
  const x = [], mirror = [];
  const number = v => { x.push(v); mirror.push(v); };
  const vector = ([a,b]) => {
    number(a*hx+b*hy);
    const side = b*hx-a*hy;
    x.push(side);
    mirror.push(-side);
  };
  number(Number(radio));
  number(Math.min(age,40)*.5);
  vector(sub(now.raw,now.view));
  vector(now.step);
  for (const lag of [2,4,8,16,32]) {
    const old = past(lag);
    const dv = sub(now.u,old.u);
    const ds = sub(now.view,old.view);
    const dp = sub(now.raw,old.raw);
    const length = now.length-old.length;
    number(Math.min(age,lag)/lag);
    number(length);
    number(norm(dv)/Math.max(.01,length));
    number(norm(ds)-norm(dv));
    number(norm(dp)-norm(dv));
    vector(dv);
    vector(sub(ds,dv));
    vector(sub(dp,dv));
  }
  for (const lag of [0,2,5]) {
    const old = rows[i - tick%2 - 2*lag];
    proposalFeatures(old,now,number,vector);
  }
  const a = net.predict(x), b = net.predict(mirror);
  const ahead = .5*(a[0]+b[0]), side = .5*(a[1]-b[1]);
  return [ahead*hx-side*hy, ahead*hy+side*hx];
}

export class Tracker {
  #net;
  #radio;
  #strength;
  #tick = 0;
  #age = 0;
  #rows = [];
  #length = 0;
  #u = [0,0];
  #recent = [];
  #delta = [0,0];
  #last = null;
  #previous = null;

  constructor(data, mode, strength) {
    if (mode !== 'research' && mode !== 'phone') throw new TypeError('Unknown sensor mode');
    if (!Number.isFinite(strength) || strength < 0 || strength > 1)
      throw new RangeError('Invalid correction strength');
    if (data?.params?.mean?.length !== WIDTH) throw new TypeError('Expected 82 features');
    this.#net = network(data);
    this.#radio = mode === 'research';
    this.#strength = strength;
  }

  get size() { return this.#rows.length; }

  // Pass both positions as null for a missing fix. Dropped ticks still advance
  // the proposal clock and contribute to the next movement budget.
  update(s, view, v, z, q) {
    const i = this.#tick;
    const grid = proposals(i%2 === 0,z,q);
    const step = v === null ? null : vector(v,2);
    if ((s === null) !== (view === null)) throw new TypeError('Unpaired positions');
    const raw = s === null ? null : vector(s,3);
    const shown = view === null ? null : vector(view,3);
    const valid = shown !== null && step !== null && shown[2] === raw[2];
    const reset = !valid || !this.#rows.length || this.#rows.at(-1).view[2] !== shown[2];
    const age = reset ? 0 : this.#age+1;
    const rows = reset ? [] : this.#rows.slice(-32);
    const u = valid ? add(this.#u,step) : this.#u;
    const length = this.#length + (valid ? norm(step) : 0);
    if (!Number.isFinite(length)) throw new RangeError('Excessive displacement');
    if (valid) rows.push({raw,view:shown,step,u,length,grid});
    const recent = reset ? [] : this.#recent.slice(-2);
    let delta = reset ? [0,0] : this.#delta;
    let output = null;
    if (shown) {
      const jump = residual(this.#net,this.#radio,rows,age,i);
      recent.push(bound(times(jump,this.#strength),6));
      const goal = times(recent.reduce(add,[0,0]),1/recent.length);
      delta = add(delta,bound(sub(goal,delta),.65));
      let aim = add(shown,delta);
      if (this.#last) {
        const budget = 1.5*(i-this.#previous);
        aim = add(this.#last,bound(sub(aim,this.#last),budget));
      }
      if (!aim.every(Number.isFinite)) throw new RangeError('Nonfinite position');
      output = [...aim,shown[2]];
      this.#last = aim;
      this.#previous = i;
    }
    this.#u = u;
    this.#length = length;
    this.#rows = rows;
    this.#age = age;
    this.#recent = recent;
    this.#delta = delta;
    this.#tick++;
    return output;
  }
}

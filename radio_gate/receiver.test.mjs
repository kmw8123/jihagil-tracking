import assert from 'node:assert/strict'
import test from 'node:test'
import {spawnSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
import {RadioGate} from './receiver.mjs'

function play(walk) {
  const gate = new RadioGate()
  return walk.map(frame => gate.push(...frame))
}

function pulses(n, wifi=[], ble=[]) {
  return Array.from({length:n},(_,i)=>[i/2,wifi.includes(i),ble.includes(i)])
}

test('cold start lasts exactly ten frames even without any signal', () => {
  const rows = play(pulses(100))
  for (const [i,row] of rows.entries())
    assert.deepEqual(row,{age:20,recent:0,count:0,trust:0,scale:i<10 ? 0 : 1})
})

test('a simultaneous Wi-Fi and BLE receipt counts once, and both windows expire', () => {
  const rows = play(pulses(41,[0],[0]))
  assert.deepEqual(rows[0],{age:0,recent:1,count:1,trust:1,scale:0})
  assert.equal(rows[5].trust,.5)
  assert.equal(rows[9].recent,1)
  assert.equal(rows[9].scale,0)
  assert.deepEqual(rows[10],{age:5,recent:0,count:1,trust:0,scale:1})
  assert.deepEqual(rows[39],{age:19.5,recent:0,count:1,trust:0,scale:1})
  assert.deepEqual(rows[40],{age:20,recent:0,count:0,trust:0,scale:1})
  assert.deepEqual(play(pulses(41,[0])),rows)
  assert.deepEqual(play(pulses(41,[],[0])),rows)
})

test('frequent pulses sustain trust, then fade and leave the 40-frame window', () => {
  const rows = play(pulses(44,[0,2],[1,3]))
  assert.deepEqual(rows[23],{age:10,recent:0,count:4,trust:1,scale:0})
  assert.deepEqual(rows[33],{age:15,recent:0,count:4,trust:.5,scale:.5})
  assert.equal(rows[40].count,3)
  assert.ok(Math.abs(rows[40].trust-.1)<1e-15)
  assert.equal(rows[41].count,2)
  assert.equal(rows[42].trust,0)
  assert.equal(rows[43].count,0)
  const full = play(pulses(200).map(([t])=>[t,true,true]))
  assert.deepEqual(full.at(-1),{age:0,recent:10,count:40,trust:1,scale:0})
})

test('gaps and short intervals discard earlier receipts and restart warmup', () => {
  for (const interval of [.499998,.500002,4]) {
    const gate = new RadioGate()
    for (let i=0;i<60;i++) gate.push(i/2,true,true)
    const restart = 29.5+interval
    const expected = play(pulses(42,[0]))
    for (const [i,ref] of expected.entries())
      assert.deepEqual(gate.push(restart+i/2,i===0,false),ref)
  }
  const gate = new RadioGate()
  gate.push(10,true,false)
  assert.equal(gate.push(10.5000008,false,false).age,.5)
  assert.equal(gate.push(11,false,false).age,1)
})

test('rejected inputs consume no time slot and returned objects are independent', () => {
  const gate = new RadioGate()
  const row = gate.push(4,true,false)
  row.count = 100
  for (const t of [4,3,NaN,Infinity,null,'4.5'])
    assert.throws(()=>gate.push(t,false,false),RangeError)
  for (const value of [0,1,'true',undefined,null,{}]) {
    assert.throws(()=>gate.push(4.5,value,true),TypeError)
    assert.throws(()=>gate.push(4.5,true,value),TypeError)
  }
  assert.deepEqual(gate.push(4.5,false,false),{age:.5,recent:1,count:1,trust:.9,scale:0})
})

test('stream agrees with a direct count on long synthetic walks including resets', () => {
  const gate = new RadioGate()
  let t=1.25
  let received=[]
  for (let i=0;i<2500;i++) {
    const wifi=i%37===1 || i%217<8
    const ble=i%41===4 || i%97===0
    if (i%433===0) { received=[]; t+=2 }
    t+=.5
    received.push(wifi||ble)
    const window=received.slice(-40)
    const count=window.filter(Boolean).length
    const recent=window.slice(-10).filter(Boolean).length
    const age=count ? (window.length-1-window.lastIndexOf(true))*.5 : 20
    const fresh = age<5 ? (5-age)/5 : 0
    const repeated = [0,0,1/3,2/3,1][Math.min(4,count)]*(age>10 ? (20-age)/10 : 1)
    const trust = Math.max(fresh,repeated)
    const scale = received.length<=10 ? 0 : 1-trust
    const row = gate.push(t,wifi,ble)
    assert.deepEqual([row.age,row.count,row.recent],[age,count,recent])
    assert.ok(Math.abs(row.trust-trust)<1e-15 && Math.abs(row.scale-scale)<1e-15)
  }
})

test('JSON line bridge keeps independent walks, CRLF, empty walk and final partial line', () => {
  const file = fileURLToPath(new URL('./compare.mjs',import.meta.url))
  const walks=[pulses(50,[49],[32]),[],pulses(11),pulses(1,[0])]
  const input=walks.map(w=>JSON.stringify(w)).join('\r\n')
  const proc=spawnSync(process.execPath,[file],{input,encoding:'utf8'})
  assert.equal(proc.status,0,proc.stderr)
  assert.deepEqual(proc.stdout.trimEnd().split('\n').map(x=>JSON.parse(x)),walks.map(play))
})

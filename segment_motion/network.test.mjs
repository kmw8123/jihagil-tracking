import assert from 'node:assert/strict';
import test from 'node:test';
import { network } from './network.mjs';

const zeros = n => Array(n).fill(0);
const matrix = (rows, cols) => Array.from({length: rows}, () => zeros(cols));

function fixture(width = 3) {
  return {
    format: 1, strength: {research: .5, phone: .25}, metadata: {example: true},
    params: {
      mean: zeros(width), scale: Array(width).fill(1),
      w0: matrix(width, 40), b0: zeros(40),
      w1: matrix(40, 20), b1: zeros(20),
      w2: matrix(20, 2), b2: zeros(2)
    }
  };
}

test('row-major weights, two tanh activations and unscaled linear metres', () => {
  const data = fixture();
  const p = data.params;
  p.mean = [1, 7, 3];
  p.scale = [2, 4, .5];
  p.w0[0][39] = .5;
  p.w0[1][39] = .25;
  p.w0[2][0] = -.25;
  p.b0[39] = -.3;
  p.w1[39][19] = -1.25;
  p.w1[0][19] = .5;
  p.b1[19] = .2;
  p.w2[19] = [2, -3];
  p.b2 = [3, -4];
  const model = network(JSON.parse(JSON.stringify(data)));
  const x = [5, 3, 3.5]; // standardized to [2, -1, 1]
  const h = Math.tanh(-1.25 * Math.tanh(.45) + .5 * Math.tanh(-.25) + .2);
  const y = model.predict(x);
  assert.ok(Array.isArray(y));
  assert.equal(y.length, 2);
  assert.ok(Math.abs(y[0] - (3 + 2 * h)) < 1e-13);
  assert.ok(Math.abs(y[1] - (-4 - 3 * h)) < 1e-13);
  assert.deepEqual(model.predict(Float64Array.from(x)), y);
  assert.deepEqual(model.predict(Float32Array.from(x)), y);
  assert.deepEqual(x, [5, 3, 3.5]);
});

test('clip standardized inputs in both directions at six', () => {
  const data = fixture(1);
  const p = data.params;
  p.mean[0] = 8;
  p.scale[0] = 2;
  p.w0[0][0] = .125;
  p.w1[0][0] = 1;
  p.w2[0][0] = 1;
  const model = network(data);
  const limit = Math.tanh(Math.tanh(.75));
  for (const sign of [-1, 1]) {
    assert.equal(model.predict([8 + sign * 12])[0], sign * limit);
    assert.equal(model.predict([8 + sign * 10000])[0], sign * limit);
  }
  assert.deepEqual(model.predict([8]), [0, 0]);
});

test('model and prediction snapshots are independent of later mutations', () => {
  const data = fixture(72);
  data.params.b2 = [7, 11];
  const model = network(data);
  data.params.w0[0][0] = Infinity;
  data.params.b2[1] = NaN;
  data.params.scale[6] = 0;
  const first = model.predict(zeros(72));
  first[0] = 100;
  assert.deepEqual(model.predict(zeros(72)), [7, 11]);
});

test('reject missing parameters, invalid scales and malformed matrix shapes', () => {
  for (const raw of [null, {}, {format: 2}, {format: 1}, fixture(0)])
    assert.throws(() => network(raw), TypeError);
  for (const key of ['mean','scale','w0','w1','w2','b0','b1','b2']) {
    const data = fixture();
    data.params[key].pop();
    assert.throws(() => network(data), TypeError);
  }
  for (const key of ['w0','w1','w2']) {
    const data = fixture();
    data.params[key][1].push(0);
    assert.throws(() => network(data), TypeError);
  }
  for (const bad of [0, -1, Infinity, NaN, '1', null]) {
    const data = fixture();
    data.params.scale[0] = bad;
    assert.throws(() => network(data));
  }
});

test('reject non-finite weights, holes, non-numeric inputs and arithmetic overflow', () => {
  const data = fixture();
  data.params.w2[19][1] = NaN;
  assert.throws(() => network(data), TypeError);
  data.params.w2[19][1] = 1;
  delete data.params.w0[0][39];
  assert.throws(() => network(data), TypeError);
  data.params.w0[0][39] = Number.MAX_VALUE;
  const model = network(data);
  for (const x of [null, {}, [1], [0,0,0,0], [0, ,0], [null,0,0], ['0',0,0],
                   [Infinity,0,0], [0,0,NaN], new BigInt64Array(3)])
    assert.throws(() => model.predict(x), TypeError);
  assert.throws(() => model.predict([3,0,0]), RangeError);
  assert.deepEqual(model.predict([0,0,0]), [0,0]);
});

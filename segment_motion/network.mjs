// Forward pass for one heading-relative vector. Mirroring and display strength
// belong to the caller. All layer weights are indexed [input][output].
function vector(values, size, name) {
  if (!(Array.isArray(values) || ArrayBuffer.isView(values)) || values.length !== size)
    throw new TypeError(`Expected ${name} to contain ${size} numbers`);
  const result = new Float64Array(size);
  for (let i = 0; i < size; i++) {
    const v = values[i];
    if (!Number.isFinite(v)) throw new TypeError(`Invalid ${name} at index ${i}`);
    result[i] = v;
  }
  return result;
}

function layer(weights, bias, rows, cols, index, hidden) {
  if (!Array.isArray(weights) || weights.length !== rows)
    throw new TypeError(`Expected w${index} to contain ${rows} rows`);
  const w = Array.from(weights, (row, i) => vector(row, cols, `w${index}[${i}]`));
  const b = vector(bias, cols, `b${index}`);
  return x => {
    const y = new Float64Array(cols);
    for (let i = 0; i < rows; i++) {
      const wi = w[i];
      for (let j = 0; j < cols; j++) y[j] += x[i] * wi[j];
    }
    for (let j = 0; j < cols; j++) {
      const value = y[j] + b[j];
      if (!Number.isFinite(value)) throw new RangeError(`Overflow in layer ${index}`);
      y[j] = hidden ? Math.tanh(value) : value;
    }
    return y;
  };
}

export function network(data) {
  if (data?.format !== 1) throw new TypeError('Unsupported model format');
  const p = data.params;
  const width = p?.mean?.length;
  if (!Number.isSafeInteger(width) || width < 1 || p.w0?.length !== width)
    throw new TypeError('Invalid feature dimension');
  const mean = vector(p.mean, width, 'mean');
  const scale = vector(p.scale, width, 'scale');
  if (scale.some(v => v <= 0)) throw new RangeError('Feature scales must be positive');
  const first = layer(p.w0, p.b0, width, 40, 0, true);
  const second = layer(p.w1, p.b1, 40, 20, 1, true);
  const output = layer(p.w2, p.b2, 20, 2, 2, false);
  return {
    predict(input) {
      const x = vector(input, width, 'input');
      for (let i = 0; i < width; i++) {
        const z = (x[i] - mean[i]) / scale[i];
        if (!Number.isFinite(z)) throw new RangeError('Overflow in standardization');
        x[i] = Math.max(-6, Math.min(6, z));
      }
      return Array.from(output(second(first(x))));
    }
  };
}

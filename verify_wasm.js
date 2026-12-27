// Smoke-test the exact WebAssembly file used by the interactive demo.
const assert = require('node:assert/strict');
const bytes = require('node:fs').readFileSync('site/maskstride.wasm');
const kernel = new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports;
kernel.__wasm_call_ctors();
const n = 160*90, a = kernel.blood_alloc(n, 16), b = kernel.blood_alloc(n, 16);
const out = kernel.blood_alloc(8, 16);
const x = new Uint8Array(kernel.memory.buffer, a, n);
const y = new Uint8Array(kernel.memory.buffer, b, n);
const score = new Float64Array(kernel.memory.buffer, out, 1);
for (const length of [1, 31, 32, 33, 63, 64, 65, n]) {
  x.fill(2); y.fill(255);
  for (const mode of [0, 1]) {
    assert.equal(kernel.ms_single(a, length, b, length, mode, out, 1), 1);
    assert.equal(score[0], 1);
  }
  y.fill(0);
  assert.equal(kernel.ms_single(a, length, b, length, 0, out, 1), 1);
  assert.equal(score[0], 0);
}
console.log('WebAssembly smoke tests passed');

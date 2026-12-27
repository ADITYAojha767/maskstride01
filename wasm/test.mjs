import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { load } from "./index.mjs";

const bytes = await readFile(new URL("./maskstride.wasm", import.meta.url));
assert.deepEqual(bytes, await readFile(new URL("../site/maskstride.wasm", import.meta.url)));
const f = await load(bytes);
assert.throws(() => f([], []), TypeError);
assert.throws(() => f(Uint8Array.of(1), Uint8Array.of(2,3)), RangeError);
assert.throws(() => f(Uint8Array.of(1), Uint8Array.of(2), "other"), TypeError);
for (const size of [1, 31, 32, 33, 63, 64, 65, 128, 1025, 65536]) {
  const x = new Uint8Array(size).fill(2), y = new Uint8Array(size).fill(1);
  y[0]=0;
  assert.equal(f(x,y), (size-1)/size);
  assert.equal(f(x,y,"dice"), 2*(size-1)/(size+size-1));
}
console.log("Adapter and packaged Blood module verified");

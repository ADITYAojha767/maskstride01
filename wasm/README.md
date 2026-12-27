# Maskstride for WebAssembly SIMD

This thin JavaScript binding runs the same Blood kernel as the native Maskstride library. It supports one pair of equal-size, flattened binary masks, up to 64 MiB each. Nonzero bytes are foreground. Empty foreground on both sides scores zero.

```js
import { load } from "maskstride";
const overlap = await load();
const a = Uint8Array.of(1, 1, 0, 0);
const b = Uint8Array.of(0, 1, 1, 0);
console.log(overlap(a, b));          // 1/3
console.log(overlap(a, b, "dice"));  // 0.5
```

Requires a WebAssembly SIMD runtime. In a browser, serve the wasm file adjacent to index.mjs or pass its ArrayBuffer to load. Node.js 18+ reads the adjacent file automatically. For the full matrix API use the [native package](https://github.com/Bloodstride-Labs/maskstride).

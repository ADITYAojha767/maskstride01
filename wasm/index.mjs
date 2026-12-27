/** Thin typed-array adapter. Every score comes from the compiled Blood kernel. */
export async function load(bytes) {
  if (!bytes) {
    const url = new URL("./maskstride.wasm", import.meta.url);
    if (url.protocol === "file:") {
      const fs = await import("node:fs/promises");
      bytes = await fs.readFile(url);
    } else {
      bytes = await (await fetch(url)).arrayBuffer();
    }
  }
  const { instance } = await WebAssembly.instantiate(bytes);
  const api = instance.exports;
  api.__wasm_call_ctors();
  return function overlap(a, b, metric = "iou") {
    if (!(a instanceof Uint8Array && b instanceof Uint8Array))
      throw new TypeError("Expected two Uint8Array masks");
    if (!a.length || a.length !== b.length || a.length > 67108864)
      throw new RangeError("Use equal nonzero lengths up to 64 MiB each");
    if (metric !== "iou" && metric !== "dice") throw new TypeError("Unknown metric");
    const n = a.length, size = 2*n + 16;
    const ptr = api.blood_alloc(size, 16);
    if (!ptr) throw new RangeError("Kernel allocation failed");
    try {
      const data = new Uint8Array(api.memory.buffer);
      data.set(a, ptr);
      data.set(b, ptr + n);
      const out = ptr + 8 * Math.ceil(2*n / 8);
      if (api.ms_single(ptr, n, ptr+n, n, Number(metric === "dice"), out, 1) !== 1)
        throw new RangeError("Kernel rejected the inputs");
      return new Float64Array(api.memory.buffer, out, 1)[0];
    } finally {
      api.blood_free(ptr, size);
    }
  };
}
export { loadVision } from "./vision.mjs";

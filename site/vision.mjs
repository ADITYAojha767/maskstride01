/** Compact uint8 image adapter around the Blood WebAssembly module. */
export async function loadVision(bytes) {
  if (!bytes) {
    const url = new URL("./maskstride.wasm", import.meta.url);
    if (url.protocol === "file:") {
      const fs = await import("node:fs/promises");
      bytes = await fs.readFile(url);
    } else {
      const response = await fetch(url);
      if (!response.ok) throw Error("Maskstride kernel unavailable");
      bytes = await response.arrayBuffer();
    }
  }
  const {instance} = await WebAssembly.instantiate(bytes);
  const e = instance.exports;
  e.__wasm_call_ctors();

  function check(image, channels = [1, 3, 4]) {
    const {data, width, height} = image;
    if (!(data instanceof Uint8Array || data instanceof Uint8ClampedArray))
      throw TypeError("Expected Uint8Array or Uint8ClampedArray data");
    if (![width, height].every(n => Number.isSafeInteger(n) && n > 0) || width*height > 16777216)
      throw RangeError("Expected a positive width and height with at most 16 megapixels");
    const count = data.length/(width*height);
    if (!channels.includes(count)) throw RangeError("Bad data length or channel count");
    return count;
  }

  // Every allocation is local to one call. Return copies, never aliases into
  // growable Wasm memory. Read the memory buffer again after native calls.
  function invoke(image, size, run, read) {
    const {data, width, height} = image;
    const n = data.byteLength, aligned = Math.ceil(n/16)*16;
    const total = aligned + size;
    const ptr = e.blood_alloc(total, 16);
    if (!ptr) throw RangeError("Allocation failed");
    const out = ptr + aligned;
    try {
      new Uint8Array(e.memory.buffer, ptr, n).set(data);
      const status = run(ptr, n, out, BigInt(height), BigInt(width));
      if (status <= 0) throw RangeError("Invalid input to Blood kernel");
      if (read) return read(out, status);
      return {width, height, data: new Uint8Array(e.memory.buffer, out, size).slice()};
    } finally {
      e.blood_free(ptr, total);
    }
  }

  function cvtColor(image, code) {
    const channels = check(image);
    if (![4,6,7,8,10,11,40,41].includes(code)) throw RangeError("Unsupported color code");
    const n = image.width*image.height*([6,7,10,11].includes(code) ? 1 : 3);
    return invoke(image, n, (p,len,out) => e.ms_color(p,len,channels,code,out,n));
  }

  function threshold(image, cutoff = 127, maximum = 255, mode = 0) {
    check(image, [1]);
    if (![cutoff, maximum].every(x => Number.isInteger(x) && x >= 0 && x <= 255)
        || ![0,1,2,3,4,8,9,10,11,12].includes(mode)) throw RangeError("Invalid threshold");
    const size = image.data.length;
    return invoke(image, size,
      (p,n,out) => e.ms_threshold(p,n,cutoff,maximum,mode,out,n),
      (out,status) => [status-1, {width:image.width, height:image.height,
        data:new Uint8Array(e.memory.buffer, out, size).slice()}]);
  }

  function measure(image) {
    check(image, [1]);
    return invoke(image, 40, (p,n,out,h,w) => e.ms_measure(p,n,h,w,out,5),
      out => {
        const [count, ...box] = Array.from(new BigUint64Array(e.memory.buffer, out, 5), Number);
        return {count, box};
      });
  }

  function filter(image, op) {
    check(image, [1]);
    const size = image.data.length;
    return invoke(image, size+9, (p,n,out,h,w) => {
      new Uint8Array(e.memory.buffer, out+n, 9).fill(1);
      return e.ms_morph(p,n,h,w,out+n,9,3n,3n,op,out,n);
    }, out => ({width:image.width,height:image.height,
                data:new Uint8Array(e.memory.buffer,out,size).slice()}));
  }

  function connectedComponents(image, connectivity=8) {
    check(image, [1]);
    if (![4,8].includes(connectivity)) throw RangeError("Choose 4 or 8 neighbors");
    return invoke(image, image.data.length*4, (p,n,out,h,w) =>
      e.ms_label(p,n,h,w,connectivity,out,n), (out,count) => ({
        count, labels:new Int32Array(e.memory.buffer,out,image.data.length).slice()
      }));
  }
  return {cvtColor, threshold, measure, erode:a=>filter(a,0), dilate:a=>filter(a,1),
          connectedComponents, COLOR_BGR2GRAY:6, COLOR_RGB2GRAY:7, COLOR_RGBA2GRAY:11,
          COLOR_BGR2HSV:40, COLOR_RGB2HSV:41, THRESH_BINARY:0, THRESH_BINARY_INV:1, THRESH_OTSU:8};
}

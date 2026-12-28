# Maskstride for WebAssembly SIMD

[Interactive image and video lab](https://maskstride.vercel.app/#vision) · [Source](https://github.com/Bloodstride-Labs/maskstride/tree/v0.3.0/wasm)

This thin JavaScript binding runs the same Blood kernel as the native Maskstride library. The overlap entry point supports one pair of equal-size, flattened binary masks, up to 64 MiB each. Nonzero bytes are foreground. Empty foreground on both sides scores zero.

## Install from npm

```sh
npm install maskstride@0.3.0
```

For the latest release, run `npm install maskstride`. See the [npm package](https://www.npmjs.com/package/maskstride) for published versions. To try the example below with Node.js 18+, save it as `example.mjs` and run `node example.mjs`.

## Compare two masks

```js
import { load } from "maskstride";
const overlap = await load();
const a = Uint8Array.of(1, 1, 0, 0);
const b = Uint8Array.of(0, 1, 1, 0);
console.log(overlap(a, b));          // 1/3
console.log(overlap(a, b, "dice"));  // 0.5
```

Requires a WebAssembly SIMD runtime. In a browser, serve the wasm file adjacent to index.mjs or pass its ArrayBuffer to load. Node.js 18+ reads the adjacent file automatically. For the full matrix API use the [native package](https://github.com/Bloodstride-Labs/maskstride).

## Image operations

```js
import { loadVision } from "maskstride";
const ms = await loadVision();
const rgb = { width: 2, height: 1, data: Uint8Array.of(255, 0, 0, 0, 255, 0) };
const gray = ms.cvtColor(rgb, ms.COLOR_RGB2GRAY);
const [cutoff, binary] = ms.threshold(gray, 100);
console.log(ms.measure(binary)); // count 1 and box [1, 0, 1, 1]
console.log(ms.connectedComponents(binary).count); // 2 including background
```

Pass tightly packed Uint8Array or Uint8ClampedArray data with positive width and height. The adapter infers one, three or four channels and caps images at 16,777,216 pixels. Convert to grayscale for threshold, measure, erode, dilate and connectedComponents. Erosion and dilation use a 3 × 3 square. For automatic thresholding call `ms.threshold(gray, 0, 255, ms.THRESH_OTSU)`. Each output owns a copy independent of the WebAssembly heap.

## Contours in 0.3.0

```js
const { contours, hierarchy } = ms.findContours(binary, ms.RETR_TREE, ms.CHAIN_APPROX_SIMPLE);
for (const points of contours) {
  console.log(ms.contourArea(points), ms.arcLength(points, true));
}
```

Curves are flat Int32Array pairs in x,y order. The hierarchy contains next, previous, first child and parent indexes per curve. Contour extraction accepts single-channel masks up to 4,194,304 pixels. The JavaScript adapter provides kernels, while camera consent, video decoding and stream cleanup belong to the host. See the example in site/workbench.mjs.

## Track a short sequence from a checkout

Use Node 22+ with the current source tree. These APIs are newer than the 0.3.0 packages.

For binary images call vision.measureComponents(image, 4 or 8). It reports foreground objects in label order, excluding background and holes. Object IDs are local to each frame. Create a persistent session with vision.createTracker({minIoU: 0.25, maxMissed: 1}). Push one array of [x,y,width,height] boxes per frame, including an empty list for a missed frame. Coordinates must be nonnegative signed 32-bit integers and sizes positive. Call finish() once at the end to flush active tracks.

The Blood kernel projects each box with constant velocity from its last two observations. In ascending track ID order it takes the highest IoU still available at or above the threshold, breaking ties by detection order. This greedy policy can switch identities during merged detections, abrupt turns or long occlusions. It does not infer hidden objects. The tracker keeps at most 1,024 active tracks and accepts up to 1,024 detections per frame. Use a threshold in (0,1] and a missed-frame budget from 0 to 10,000. An invalid frame leaves the session unchanged.

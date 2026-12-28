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

const { loadVision } = await import("./index.mjs");
const vision = await loadVision();
assert.deepEqual(await readFile(new URL("./vision.mjs", import.meta.url)),
                 await readFile(new URL("../site/vision.mjs", import.meta.url)));
const pixels = {width:3,height:1,data:Uint8Array.of(255,0,0,255,0,255,0,255,0,0,255,255)};
const gray = vision.cvtColor(pixels, vision.COLOR_RGBA2GRAY);
assert.deepEqual([...gray.data], [76,150,29]);
const [cut, foreground] = vision.threshold(gray, 100);
assert.equal(cut, 100);
assert.deepEqual(vision.measure(foreground), {count:1,box:[1,0,1,1]});
assert.deepEqual([...vision.dilate(foreground).data], [255,255,255]);
assert.deepEqual([...vision.erode(foreground).data], [0,0,0]);
assert.equal(vision.connectedComponents(foreground).count, 2);
for (let iter = 0; iter < 6; ++iter) {
  const a = {width:513,height:247,data:new Uint8Array(513*247)};
  for (let i=0;i<a.data.length;i+=2) a.data[i]=255;
  assert.equal(vision.connectedComponents(a,4).count,1 + Math.ceil(a.data.length/2));
  assert.equal(vision.connectedComponents(a,8).count,2);
  const [level,b] = vision.threshold(a,0,255,8);
  assert.equal(level,0);
  assert.deepEqual(a.data,b.data);
}
assert.throws(()=>vision.threshold(pixels,42),RangeError);
console.log("Vision API, memory reuse and component counts verified");

const shape = {width:7,height:7,data:new Uint8Array(49).fill(255)};
for (let y=1;y<=5;y++) shape.data.fill(0,y*7+1,y*7+6);
shape.data[24]=1;
const {contours,hierarchy}=vision.findContours(shape);
assert.equal(contours.length,3);
assert.deepEqual(Array.from(hierarchy),[-1,-1,1,-1,-1,-1,2,0,-1,-1,-1,1]);
assert.equal(vision.contourArea(contours[0],true),-36);
assert.equal(vision.arcLength(contours[0],true),24);
const grid={width:81,height:81,data:new Uint8Array(81*81)};
for(let y=0;y<81;y+=2)for(let x=0;x<81;x+=2) grid.data[y*81+x]=1;
assert.equal(vision.findContours(grid,0,1).contours.length,41*41);
console.log("Nested contours, geometry and capacity retry verified");

const box=x=>[x,0,4,4]
const tracker=vision.createTracker({minIoU:.3,maxMissed:1})
const births=tracker.push([box(0),box(8)])
births[0].box[0]=99
assert.deepEqual(tracker.push([box(2),box(6)]).map(r=>r.id),[1,2])
assert.deepEqual(tracker.push([]),[])
const crossed=tracker.push([box(2),box(6)])
assert.deepEqual(crossed.map(r=>[r.id,r.detection]),[[1,1],[2,0]])
assert.deepEqual(tracker.push([]),[])
assert.deepEqual(tracker.push([]).map(r=>r.lastSeen),[3,3])
assert.equal(tracker.push([box(0)])[0].id,3)
assert.equal(tracker.finish()[0].lastSeen,6)
assert.deepEqual(tracker.finish(),[])
assert.throws(()=>tracker.push([]))
const tie=vision.createTracker({maxMissed:0})
tie.push([box(5),box(5)])
assert.throws(()=>tie.push([[1,2,0,4]]))
assert.deepEqual(tie.push([box(5)]).map(r=>[r.id,r.frame,r.event]),[[1,1,'match'],[2,1,'exit']])
assert.throws(()=>vision.createTracker({minIoU:0}))
assert.throws(()=>vision.createTracker({maxMissed:1.5}))
const edge=vision.createTracker({minIoU:1})
edge.push([box(0)])
assert.deepEqual(edge.push([box(1)]).map(x=>x.event),['birth'])
const capped=vision.createTracker()
capped.push(Array.from({length:1024},()=>box(0)))
assert.throws(()=>capped.push([box(100)]))
assert.equal(capped.finish()[0].frame,1)
console.log('Crossing, occlusion, expiry, tie and capacity tests passed')

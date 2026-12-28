import assert from 'node:assert/strict'
import {readFile} from 'node:fs/promises'
import {run} from '../tools/objects.mjs'
const raw=await readFile(new URL('../examples/input.pgm',import.meta.url))
const input=raw

const report=run(input,127)
assert.equal(report.count,8)
assert.equal(report.components,2)
assert.equal(report.outlines.length,2)
assert.equal(report.outlines[0].area,1)
assert.equal(run(input).count,8)
assert.equal(run(input,255).components,0)
assert.throws(()=>run(input.subarray(0,-1)))
assert.throws(()=>run(input,256))

console.log('maskstride workflow checks passed')

import {track} from '../tools/track.mjs'
import {loadVision} from '../site/vision.mjs'
const vision=await loadVision()
assert.deepEqual(report.objects.map(o=>o.centroid),[[.5,.5],[5.5,.5]])
const diagonal={width:2,height:2,data:Uint8Array.of(1,0,0,1)}
assert.equal(vision.measureComponents(diagonal,8).length,1)
const singles=vision.measureComponents(diagonal,4)
assert.deepEqual(singles[1],{id:2,area:1,box:[1,1,1,1],centroid:[1,1]})
const ring={width:3,height:3,data:Uint8Array.of(1,1,1,1,0,1,1,1,1)}
assert.deepEqual(vision.measureComponents(ring),[{id:1,area:8,box:[0,0,3,3],centroid:[1,1]}])
const file=new URL('../examples/input.pgm',import.meta.url)
const events=await track([file,file],{cutoff:127})
assert.deepEqual(events.map(e=>e.event),['birth','birth','match','match','exit','exit'])
assert.equal(events[2].area,4)
console.log('Components, connectivity, holes and PGM trajectory checks passed')

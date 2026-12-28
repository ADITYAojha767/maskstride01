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

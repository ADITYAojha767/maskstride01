import assert from 'node:assert/strict'
import {readFile} from 'node:fs/promises'
import {execute} from '../site/workbench/operation.mjs'
import {config} from '../site/workbench/config.mjs'
const sample=Object.fromEntries(config.fields.map(f=>[f.id,f.value]))
const check=(values={})=>execute({...sample,sample:true,...values},url=>readFile(url))
const result=await check()
assert.ok(result.report!==undefined||result.file)

assert.equal(result.stats.Retained,2)
assert.equal(result.picture.rgba.length,320*180*4)
assert.equal((await check({auto:'fixed',cut:200})).stats.Detected,1)
assert.equal((await check({min:9999})).rows.length,0)
assert.equal((await check({polarity:'dark'})).stats.Detected,1)
await assert.rejects(check({auto:'fixed',cut:256}))

console.log('Maskstride workbench checks passed')

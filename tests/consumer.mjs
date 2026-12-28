import assert from 'node:assert/strict'
import {loadVision} from 'maskstride'
const vision=await loadVision()
const tracker=vision.createTracker()
assert.equal(tracker.push([[0,0,3,3]])[0].event,'birth')
assert.equal(tracker.finish()[0].lastSeen,0)

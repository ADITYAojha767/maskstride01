import {readFile,stat} from 'node:fs/promises'
import {pathToFileURL} from 'node:url'
import {loadVision} from '../site/vision.mjs'
import {run} from './objects.mjs'

export async function track(files,{cutoff='auto',minIoU=.25,maxMissed=1}={}){
  if(!files.length||files.length>500)throw RangeError('Supply 1 to 500 P5 frames')
  const vision=await loadVision()
  const tracker=vision.createTracker({minIoU,maxMissed})
  let shape
  const events=[]
  for(const file of files){
    const info=await stat(file)
    if(!info.isFile()||info.size>8*1024*1024)throw RangeError('Expected a PGM file up to 8 MiB')
    const frame=run(await readFile(file),cutoff)
    const size=frame.width+'x'+frame.height
    if(shape&&size!==shape)throw Error('All frames must have the same dimensions')
    shape=size
    for(const event of tracker.push(frame.objects.map(o=>o.box))){
      const measurement=frame.objects[event.detection]
      events.push(measurement?{...event,area:measurement.area,centroid:measurement.centroid}:event)
    }
  }
  return events.concat(tracker.finish())
}

if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
  try{
    const [minIoU,maxMissed,...files]=process.argv.slice(2)
    if(!files.length)throw Error('Usage: node tools/track.mjs MIN_IOU MAX_MISSED FRAME.pgm ...')
    console.log(JSON.stringify(await track(files,{minIoU:Number(minIoU),maxMissed:Number(maxMissed)})))
  }catch(e){console.error(e.message);process.exitCode=1}
}

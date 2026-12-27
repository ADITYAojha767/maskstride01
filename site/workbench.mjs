import { loadVision } from "./vision.mjs";
const el = id => document.getElementById(id);
const source = el("sourceImage"), mask = el("outputMask");
const ctx = source.getContext("2d", {willReadFrequently:true});
const result = mask.getContext("2d");
let vision, gray, pending, ticket = 0;

function prepare() {
  const {width, height} = source;
  const pixels = ctx.getImageData(0, 0, width, height);
  gray = vision.cvtColor(pixels, vision.COLOR_RGBA2GRAY);
  mask.width = width;
  mask.height = height;
  render();
}

function example() {
  ++ticket;
  source.width = 640;
  source.height = 400;
  ctx.fillStyle = "#211517";
  ctx.fillRect(0,0,640,400);
  for (const [x,y,r,warm] of [[128,119,73,1],[306,240,100,0],[518,105,63,0],[510,289,53,1],[122,288,40,0]]) {
    const g=ctx.createRadialGradient(x-r*.31,y-r*.47,3,x,y,r);
    g.addColorStop(0,"#fffbe2");
    g.addColorStop(.45,warm?"#ff9e38":"#ff6941");
    g.addColorStop(.85,"#d52b0d");
    g.addColorStop(1,"#541712");
    ctx.fillStyle=g;
    ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fill();
  }
  el("pickImage").value="";
  el("photoName").textContent="Studio sample";
  el("autoCut").checked=true;
  el("invertMask").checked=false;
  el("cleanMask").checked=true;
  prepare();
}

function render() {
  if (!gray) return;
  const {width, height} = gray;
  const automatic = el("autoCut").checked;
  const mode = (automatic ? vision.THRESH_OTSU : 0) | (el("invertMask").checked ? 1 : 0);
  const [cutoff,binary] = vision.threshold(gray, Number(el("cutoff").value),255,mode);
  const clean = el("cleanMask").checked ? vision.dilate(vision.erode(binary)) : binary;
  const {count,box} = vision.measure(clean);
  const regions = vision.connectedComponents(clean).count - 1;
  const image = result.createImageData(width,height);
  for (let j=0;j<clean.data.length;j++) {
    const i=j*4;
    image.data[i]=image.data[i+1]=image.data[i+2]=clean.data[j];
    image.data[i+3]=255;
  }
  result.putImageData(image,0,0);
  el("cutoff").value=cutoff;
  el("chosen").textContent=cutoff;
  el("area").textContent=count.toLocaleString("en-US");
  el("objectCount").textContent=regions.toLocaleString("en-US");
  el("box").textContent=count?box.join(", "):"Empty";
  el("photoNote").textContent=width+" × "+height+" px · 8-connected regions · Box in x, y, width, height";
  el("saveMask").disabled=false;
}

function refresh() {
  cancelAnimationFrame(pending);
  pending=requestAnimationFrame(()=>{
    try {render()} catch {el("photoNote").textContent="Processing failed. Try a smaller image."}
  });
}

async function choose() {
  const file = el("pickImage").files[0];
  if (!file) return;
  const current = ++ticket;
  if (!["image/jpeg","image/png","image/webp"].includes(file.type) || file.size > 16*1024*1024) {
    el("photoNote").textContent="Choose a JPEG, PNG or WebP image up to 16 MiB.";
    return;
  }
  let bitmap;
  try {
    bitmap=await createImageBitmap(file);
    if (current!==ticket) return;
    const scale=Math.min(1,1280/Math.max(bitmap.width,bitmap.height));
    source.width=Math.max(1,Math.round(bitmap.width*scale));
    source.height=Math.max(1,Math.round(bitmap.height*scale));
    ctx.fillStyle="black";
    ctx.fillRect(0,0,source.width,source.height);
    ctx.drawImage(bitmap,0,0,source.width,source.height);
    el("photoName").textContent=file.name;
    prepare();
  } catch {
    if(current===ticket) el("photoNote").textContent="Could not read this file. Try a different photo.";
  } finally { bitmap?.close() }
}

el("saveMask").onclick=()=>mask.toBlob(blob=>{
  if (!blob) return;
  const a=document.createElement("a");
  a.href=URL.createObjectURL(blob);
  a.download="maskstride-mask.png";
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),10000);
},"image/png");
try {
  vision=await loadVision();
  example();
  el("labControls").disabled=false;
  el("pickImage").onchange=choose;
  el("restore").onclick=example;
  el("cutoff").oninput=()=>{el("autoCut").checked=false;refresh()};
  for(const id of ["autoCut","cleanMask","invertMask"]) el(id).onchange=refresh;
} catch {el("photoNote").textContent="This tool requires WebAssembly SIMD. Try a current browser."}

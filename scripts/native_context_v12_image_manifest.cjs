#!/usr/bin/env node
// Reproduce this installed client's JPEG normalization locally; no CLI entry point,
// network, model request, source-image mutation, or execution of application startup.
const fs=require('fs'),path=require('path'),crypto=require('crypto');
const root=path.resolve(__dirname,'..');
const client='/Users/wusai/.local/share/cursor-agent/versions/2026.11.11-b912975';
const sha=b=>crypto.createHash('sha256').update(b).digest('hex');
const main=fs.readFileSync(path.join(client,'index.js'),'utf8');
const marker='var __webpack_modules__=';
const start=main.indexOf(marker)+marker.length,end=main.indexOf(',__webpack_module_cache__');
if(start<marker.length||end<start)throw Error('unsupported client bundle');
// Evaluate only the module-definition object, never the application's runtime/entry.
const mainModules=eval('('+main.slice(start,end)+')');
const modules={...mainModules,...require(path.join(client,'8096.index.js')).modules},cache={};
function req(id){
 if(cache[id])return cache[id].exports;
 if(!modules[id])throw Error('unbundled dependency: '+id);
 const module=cache[id]={exports:{}};modules[id](module,module.exports,req);return module.exports;
}
req.d=(e,defs)=>{for(const k in defs)if(!Object.hasOwn(e,k))Object.defineProperty(e,k,{enumerable:true,get:defs[k]})};
req.r=e=>{Object.defineProperty(e,'__esModule',{value:true});Object.defineProperty(e,Symbol.toStringTag,{value:'Module'})};
req.n=e=>{const g=e&&e.__esModule?()=>e.default:()=>e;req.d(g,{a:g});return g};
req.o=(o,k)=>Object.hasOwn(o,k);req.g=globalThis;
const get=s=>{const keys=Object.keys(modules).filter(k=>k.endsWith(s));if(keys.length!==1)throw Error('ambiguous module '+s);return req(keys[0])};
const {createJimp}=get('@jimp/core/dist/esm/index.js');
const jpeg=get('@jimp/js-jpeg/dist/esm/index.js').default;
const {methods}=get('@jimp/plugin-resize/dist/esm/index.js');
const Jimp=createJimp({formats:[jpeg],plugins:[methods]});
function fit(w,h){
 const longest=Math.max(w,h),shortest=Math.min(w,h);
 if(longest<=1024||shortest<8)return [w,h];
 let scale=1024/longest,ww=Math.max(1,Math.round(w*scale)),hh=Math.max(1,Math.round(h*scale));
 if(ww<8||hh<8){scale=8/shortest;ww=Math.max(8,Math.round(w*scale));hh=Math.max(8,Math.round(h*scale))}
 return [ww,hh];
}
(async()=>{
 const packets=JSON.parse(fs.readFileSync(path.join(root,'outputs/native-context-v12-run/packets.json')));
 const entries={};
 for(const c of packets)for(const s of c.candidates){
  if(s.modality!=='image'||entries[s.image_sha256])continue;
  const file=path.join(c.raw_image_root,s.img_path),raw=fs.readFileSync(file);
  if(sha(raw)!==s.image_sha256)throw Error('changed source');
  if(raw[0]!==255||raw[1]!==216)throw Error('only JPEG sources supported');
  const im=await Jimp.read(raw),original=[im.width,im.height];
  let [w,h]=fit(...original),data=raw,reencoded=false;
  if(w!==im.width||h!==im.height||raw.length>1048576){
   if(w!==im.width||h!==im.height)im.resize({w,h});
   data=await im.getBuffer('image/jpeg');reencoded=true;
   while(data.length>1048576&&w>8&&h>8){w=Math.max(8,Math.round(.8*w));h=Math.max(8,Math.round(.8*h));im.resize({w,h});data=await im.getBuffer('image/jpeg')}
  }
  entries[s.image_sha256]={source_sha256:s.image_sha256,source_size:raw.length,source_dimensions:original,
   delivered_sha256:sha(data),delivered_blob_id:crypto.createHash('sha256').update(data).digest('base64'),
   delivered_size:data.length,delivered_dimensions:[w,h],mime_type:'image/jpeg',reencoded,
   source_path:path.relative(root,file)};
 }
 const manifest={version:2,client_version:path.basename(client),client_files:Object.fromEntries(['index.js','8096.index.js'].map(n=>[path.join(client,n),sha(fs.readFileSync(path.join(client,n)))])),
  algorithm:'Cursor JPEG normalization: Jimp 1.6.0, fit max side 1024/min side 8; encode original JPEG; shrink 0.8 while >1MiB',entries};
 const out=path.join(root,'outputs/native-context-v12-run/image-normalization-v2.json');fs.writeFileSync(out,JSON.stringify(manifest,null,2),{flag:'wx'});
 console.log(JSON.stringify({images:Object.keys(entries).length,reencoded:Object.values(entries).filter(x=>x.reencoded).length}));
})().catch(e=>{console.error(e);process.exitCode=1});

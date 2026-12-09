// drives headless Chrome over CDP: loads the page, types a prompt, clicks generate, saves the canvas
import { spawn } from 'node:child_process'; import fs from 'node:fs';
const [,, url, out, prompt, extra] = process.argv;
const ch = spawn('google-chrome',['--headless=new','--no-sandbox','--remote-debugging-port=9333','--window-size=420,900','--enable-unsafe-webgpu','--enable-features=Vulkan,WebGPU','--use-angle=swiftshader','--use-webgpu-adapter=swiftshader','--user-data-dir=/tmp/chp', ...(extra?[extra]:[]),'about:blank'],{stdio:'ignore'});
await new Promise(r=>setTimeout(r,2500));
const tabs = await (await fetch('http://localhost:9333/json')).json();
const ws = new WebSocket(tabs.find(t=>t.type==='page').webSocketDebuggerUrl); await new Promise(r=>ws.onopen=r);
let id=0; const pend={}; ws.onmessage=e=>{const m=JSON.parse(e.data); if(m.id&&pend[m.id]) pend[m.id](m)};
const send=(method,params={})=>new Promise(r=>{const i=++id;pend[i]=r;ws.send(JSON.stringify({id:i,method,params}))});
const ev=async x=>(await send('Runtime.evaluate',{expression:x,awaitPromise:true,returnByValue:true})).result?.result?.value;
await send('Page.enable'); await send('Page.navigate',{url}); await new Promise(r=>setTimeout(r,5000));
const shot=async n=>fs.writeFileSync(n,Buffer.from((await send('Page.captureScreenshot')).result.data,'base64'));
await shot(out+'-1-loaded.png');
console.log('STATUS0', await ev("document.getElementById('status').textContent"));
await ev(`document.getElementById('prompt').value=${JSON.stringify(prompt)};document.getElementById('go').click();0`);
const t0=Date.now(); let last='';
while(Date.now()-t0<900000){ await new Promise(r=>setTimeout(r,5000)); const s=await ev("document.getElementById('status').textContent"); if(s!==last){console.log(Math.round((Date.now()-t0)/1000)+'s',s.slice(0,160)); last=s;} if(/^تم|^حصل|^فشل|^الذاكرة/.test(s)) break; }
await shot(out+'-2-running.png');
const d=await ev("document.getElementById('out').style.display==='block'?document.getElementById('out').toDataURL('image/png'):''");
if(d) fs.writeFileSync(out+'-result.png',Buffer.from(d.split(',')[1],'base64'));
console.log('IMG', !!d); ch.kill(); process.exit(0);

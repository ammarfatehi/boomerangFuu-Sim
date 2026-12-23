/**
 * Several people at one screen: made-up controllers join in the menu, are chosen, unplugged and replaced, and each must
 * steer its own fighter and no other.
 *
 *   node --experimental-websocket scripts/check-pads.mjs [http://localhost:8765] [folder for the pictures]
 */
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const url = process.argv[2] ?? 'http://localhost:8765';
const out = process.argv[3] ?? join(tmpdir(), 'bfu-ui');
mkdirSync(out, { recursive: true });
const S = (ms) => new Promise((r) => setTimeout(r, ms));
const bad = [];
const ok = (c, w) => { console.log(c ? 'ok  ' : 'BAD ', w); if (!c) bad.push(w); };

async function open(before) {
  const chrome = [process.env.CHROME, 'C:/Program Files/Google/Chrome/Application/chrome.exe', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', '/usr/bin/google-chrome', '/usr/bin/chromium'].find((c) => c && existsSync(c));
  if (!chrome) throw new Error('no Chrome: set CHROME to its path');
  const proc = spawn(chrome, ['--headless=new', `--user-data-dir=${mkdtempSync(join(tmpdir(), 'bfu-ui-'))}`, '--window-size=1600,900', '--remote-debugging-port=9465', '--ignore-gpu-blocklist', ...(process.platform === 'win32' ? ['--use-angle=d3d11'] : []), '--mute-audio', '--no-first-run', 'about:blank'], { stdio: 'ignore' });
  process.on('exit', () => proc.kill());
  let tab;
  for (let i = 0; i < 40 && !tab; i++) {
    await S(250);
    tab = await fetch('http://127.0.0.1:9465/json').then((r) => r.json()).then((l) => l.find((t) => t.type === 'page')).catch(() => null);
  }
  const ws = new WebSocket(tab.webSocketDebuggerUrl);
  await new Promise((r) => (ws.onopen = r));
  let id = 0;
  const waiting = {};
  ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id) waiting[d.id](d.result); };
  const send = (method, params = {}) => new Promise((r) => { waiting[++id] = r; ws.send(JSON.stringify({ id, method, params })); });
  const ev = async (expression) => {
    const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(`${expression.slice(0, 80)}: ${r.exceptionDetails.exception?.description}`);
    return r.result.value;
  };
  await send('Page.enable');
  await send('Page.addScriptToEvaluateOnNewDocument', { source: before });
  return {
    send, ev,
    go: (to) => send('Page.navigate', { url: to }),
    until: async (e, s = 20) => { for (const end = Date.now() + s * 1000; Date.now() < end; await S(40)) if (await ev(`!!(${e})`)) return; throw new Error(`never happened: ${e}`); },
    click: async (find) => {
      const [x, y] = await ev(`(() => { const r = ${find}.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; })()`);
      for (const type of ['mouseMoved', 'mousePressed', 'mouseReleased']) await send('Input.dispatchMouseEvent', { type, x, y, ...(type === 'mouseMoved' ? {} : { button: 'left', clickCount: 1 }) });
    },
    shot: async (name) => writeFileSync(join(out, `${name}.png`), Buffer.from((await send('Page.captureScreenshot')).data, 'base64')),
    done: async () => { void send('Browser.close'); await S(300); process.exit(bad.length ? 1 : 0); },
  };
}

const set=JSON.stringify({seats:[{bot:'human',char:'avocado'},{bot:'bot:still',char:'coffee'}],maps:['rooms'],goal:9,survival:false,powerups:false});
const p=await open(`localStorage.setItem('bfu.botmatch',${JSON.stringify(set)});
window.PADS=[];const mk=i=>({id:'Xbox Fake '+i,index:i,connected:true,mapping:'standard',axes:[0,0,0,0],buttons:Array.from({length:17},()=>({pressed:false,value:0})),timestamp:0});
window.plug=i=>PADS[i]=mk(i);window.unplug=i=>PADS[i]=null;window.btn=(i,b,on)=>{PADS[i].buttons[b]={pressed:!!on,value:on?1:0}};window.stick=(i,x,y)=>{PADS[i].axes[0]=x;PADS[i].axes[1]=y};
navigator.getGamepads=()=>PADS;window.FR=null;{const W=WebSocket;window.WebSocket=class extends W{constructor(u){super(u);this.addEventListener('message',e=>{const m=JSON.parse(e.data);if(m.type==='frame')window.FR=m})}send(d){if(d.includes('"go"'))window.WENT=true;super.send(d)}}}`);
const tap=async(i,b,ms=60)=>{await p.ev(`btn(${i},${b},1)`);await S(ms);
await p.ev(`btn(${i},${b},0)`);await S(220)};
const seats=()=>p.ev(`JSON.stringify([...document.querySelectorAll('.gm-seat:not(.empty)')].map(e=>e.querySelector('.gm-name').textContent+'/'+e.querySelector('.gm-kind').textContent))`);
await p.go(url);
await p.until(`document.querySelectorAll('.gm-thumb').length>0`);await S(2500);
let s=await seats();ok(s==='["Human/Keyboard","Practice dummy/Bot"]','starts '+s);
await p.ev('plug(0);btn(0,0,1)');await S(200);
await p.ev('btn(0,0,0)');await S(300);
s=await seats();ok(s==='["Human/Controller","Practice dummy/Bot"]','first controller takes over '+s);
await p.ev('plug(1);btn(1,0,1)');await S(200);
await p.ev('btn(1,0,0)');await S(300);
s=await seats();ok(s==='["Human/Controller 1","Practice dummy/Bot","Human/Controller 2"]','second joins '+s);
await p.ev('plug(2)');
await p.ev('btn(2,0,1);btn(1,2,1)');await S(20);
await p.ev('btn(2,0,0);btn(1,2,0)');await S(300);
s=await seats();ok(s.includes('Controller 3'),'third joins '+s);
await p.shot('pads_lobby');
// a twin that presses with a player's controller
await p.ev('plug(3)');await S(150);
await p.ev('btn(0,1,1);btn(3,0,1)');await S(120);
await p.ev('btn(0,1,0);btn(3,0,0)');await S(300);{const n=JSON.parse(await seats()).length;ok(n===4,'a controller that shows up twice does not join twice: '+n)}await p.ev('stick(0,0,1)');await S(60);
await p.ev('stick(0,0,0)');await S(200);
await p.click('document.querySelectorAll(".gm-seat")[1]');await S(500);
let l=await p.ev(`JSON.stringify([...document.querySelectorAll('.gm-bot')].slice(0,5).map(e=>e.textContent))`);ok(l.includes('HumanKeyboard')&&l.includes('HumanController 4'),'devices to choose '+l);
await p.shot('pads_seat');
await p.click('document.querySelectorAll(".gm-bot")[0]');await S(300);
await p.click(`document.querySelector('.seat .gm-back')`);await S(600);
s=await seats();ok(s==='["Human/Controller 1","Human/Keyboard","Human/Controller 2","Human/Controller 3"]','keyboard chosen by hand '+s);
await p.ev('btn(0,2,0)');const n0=JSON.parse(await seats()).length;
await p.ev(`document.querySelector('.gm-title').click()`);
await p.ev('unplug(2)');await S(300);s=await seats();ok(s.includes('No controller'),'unplugged '+s);
await p.click(`document.querySelector('.gm-fight')`);await S(500);let e=await p.ev(`document.querySelector('.gm-band')?.textContent`);ok(/Player 4 has no controller/.test(e||''),'told: '+e);
await p.shot('pads_gone');
await S(2600);
await p.ev('btn(3,0,1)');await S(100);
await p.ev('btn(3,0,0)');await S(400);s=await seats();ok(s.includes('Controller 4')&&!s.includes('No controller')&&JSON.parse(s).length===4,'another one takes its place '+s);
await p.click(`document.querySelector('.gm-fight')`);
await p.until(`window.WENT`,25);
await p.until('FR',5);
const pos=()=>p.ev(`JSON.stringify(FR.frame.players.slice(0,4).map(q=>[q.x,q.y]))`).then(JSON.parse);
const mv=(a,b)=>a.map((q,i)=>Math.hypot(q[0]-b[i][0],q[1]-b[i][1])>0.3);
for(const [i,want] of [[0,0],[1,2],[3,3]]){const a=await pos();
await p.ev(`stick(${i},${i%2?1:-1},0)`);await S(260);const b=await pos();
await p.ev(`stick(${i},0,0)`);await S(350);ok(JSON.stringify(mv(a,b))===JSON.stringify([0,1,2,3].map(k=>k===want)),`controller ${i+1} moves only player ${want+1} `+mv(a,b))}
{const a=await pos();
await p.send('Input.dispatchKeyEvent',{type:'keyDown',key:'w',code:'KeyW'});await S(260);const b=await pos();
await p.send('Input.dispatchKeyEvent',{type:'keyUp',key:'w',code:'KeyW'});ok(JSON.stringify(mv(a,b))==='[false,true,false,false]','keyboard moves only player 2 '+mv(a,b))}
await p.shot('pads_match');
await p.ev('unplug(1)');await S(300);const t0=await p.ev('FR.frame.tick');await S(400);const t1=await p.ev('FR.frame.tick');ok(t1-t0<=1,'paused when one goes '+(t1-t0));ok(await p.ev(`document.body.textContent.includes('the controller is gone')`),'and says so');
await p.shot('pads_paused');
console.log(bad.length?bad.length+' BAD':'all ok');
await p.done();

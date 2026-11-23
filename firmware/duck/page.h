// Phone / desktop page for the duck's web server. Three views (2026-11-12 redesign):
//   Drive  - stick-figure duck (joint angles from the servos, trunk tilt from the IMU), animations, beak, sticks
//   Health - status, per-servo load / temp / volt chips, the voltage graph
//   Tune   - settings grouped by what they fix, each with its default marked and a reset
// Limp is always on screen and acts on one tap; leaving Limp needs a 0.6 s hold (a pocket tap won't stand it up).
// Portrait: sticks under the view. Landscape phone and desktop: sticks at the sides. Desktop keys: WASD / arrows
// drive, IJKL head, space = Limp. Sticks zero when the page is hidden or loses focus; the firmware zeroes the
// command itself if the page goes quiet for 0.5 s. No web fonts / libraries: the phone is on the duck's own AP.
const char PAGE[] PROGMEM = R"HTML(<!doctype html><html lang=en><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no,viewport-fit=cover"><meta name="theme-color" content="#f39a2b"><title>XL-Duck</title>
<link rel="manifest" href="/manifest.json"><link rel="apple-touch-icon" href="/icon-180.png"><link rel="icon" href="/icon-192.png">
<meta name="apple-mobile-web-app-capable" content="yes"><meta name="mobile-web-app-capable" content="yes"><meta name="apple-mobile-web-app-status-bar-style" content="default"><meta name="apple-mobile-web-app-title" content="XL-Duck">
<style>
:root{--wall:#f4f5f4;--shell:#fff;--pla:#f39a2b;--pla-d:#b65f06;--servo:#1f2023;--servo-2:#55585e;--rug:#2c4570;--line:#dfe1e2;--red:#d93d25;--ok:#3bb86f;--amb:#e8a317;
 --head:ui-rounded,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
*{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
html,body{height:100%;margin:0}
body{background:var(--wall);color:var(--servo);font:15px/1.35 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;-webkit-font-smoothing:antialiased;
 display:grid;height:100vh;height:100dvh;overflow:hidden;user-select:none;-webkit-user-select:none;touch-action:manipulation;
 grid-template:"top top" auto "ban ban" auto "modes modes" auto "pan pan" 1fr "d h" auto "tabs tabs" auto/1fr 1fr;
 padding:0 env(safe-area-inset-right) 0 env(safe-area-inset-left)}
@media (orientation:landscape){body{grid-template:"d top h" auto "d ban h" auto "d modes h" auto "d pan h" 1fr "d tabs h" auto/auto minmax(0,1fr) auto}
 .st{align-self:end}.st .stick{width:min(22vw,42vh,230px)}#pan,#tabs{max-width:900px;width:100%;justify-self:center}}
button{font:inherit;color:inherit;border:0;cursor:pointer;background:none}
:focus-visible{outline:3px solid var(--rug);outline-offset:2px}
#top{grid-area:top;background:var(--pla);display:flex;align-items:center;gap:6px;padding:calc(8px + env(safe-area-inset-top)) 12px 8px}
#top h1{margin:0 auto 0 0;white-space:nowrap;font:900 24px/1 var(--head);letter-spacing:-.03em}
.pill{display:inline-flex;align-items:center;gap:6px;padding:6px 11px;border-radius:999px;background:var(--servo);color:#fff;font-weight:600;font-size:13px;white-space:nowrap}
#mode{color:var(--pla)}
.dot{width:10px;height:10px;border-radius:50%;background:#888}
#limp{padding:9px 16px;border-radius:12px;background:var(--red);color:#fff;font:900 15px var(--head);letter-spacing:.04em;box-shadow:inset 0 -3px 0 rgba(0,0,0,.2)}
#limp:active{transform:scale(.95)}#limp.on{background:var(--servo);color:var(--red)}
#bans{grid-area:ban}.ban{display:none;margin:8px 12px 0;padding:7px 12px;border-radius:12px;font-weight:600;font-size:13px}
#off{background:#ffe0d6;color:#8a2f10}#warn{background:#fff1c9;color:#6b4a00;word-break:break-all;max-height:4.4em;overflow:auto}
body.off #off,body.warn:not(.off) #warn{display:block}
#modes{grid-area:modes;display:grid;grid-template-columns:repeat(4,1fr);gap:6px;padding:10px 12px 4px}
.mb{position:relative;overflow:hidden;min-height:46px;border-radius:14px;background:var(--shell);font:800 15px var(--head);box-shadow:inset 0 -3px 0 rgba(31,32,35,.08),0 0 0 1px var(--line);transition:transform .1s}
.mb:active{transform:scale(.96)}.mb.on{background:var(--pla);box-shadow:inset 0 -3px 0 rgba(0,0,0,.12)}
.mb::after{content:"";position:absolute;inset:auto 0 0 0;height:4px;background:var(--pla-d);transform:scaleX(0);transform-origin:left}
.mb.arm::after{transform:scaleX(1);transition:transform .6s linear}
body.limp .mb small{display:block}.mb small{display:none;font:600 10px system-ui;color:var(--servo-2)}
#pan{grid-area:pan;min-height:0;position:relative;margin:6px 12px 0;background:var(--shell);border-radius:18px;box-shadow:0 0 0 1px var(--line);overflow:hidden}
#pan>section{position:absolute;inset:0;display:none;overflow-y:auto;-webkit-overflow-scrolling:touch;padding:10px 12px}
#pan>section.on{display:block}
#pan>#drive.on{display:flex;flex-direction:column;overflow:hidden;padding:0}
#view{display:block;width:100%;flex:1 1 0;height:0;min-height:0;touch-action:none}
.cap{position:absolute;left:12px;top:8px;font-size:11px;color:var(--servo-2);pointer-events:none}
#anims{display:flex;flex-wrap:wrap;gap:4px;justify-content:center;padding:4px 6px 8px;flex:none}
.an{display:flex;flex-direction:column;align-items:center;min-width:58px;padding:4px 6px;border:1px solid var(--line);border-radius:12px;background:var(--shell);font:700 12px var(--head)}
.an span{font-size:19px}.an:active,.an.on{background:var(--pla);color:#fff}
#chips{display:grid;grid-template-columns:repeat(auto-fill,minmax(100px,1fr));gap:5px;margin-bottom:14px}
#chips div{padding:6px 8px;border-radius:10px;color:#111;font:600 12px ui-monospace,Menlo,monospace;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#chips b{display:block;font:800 15px var(--head)}
h3{margin:6px 0 8px;font:800 16px var(--head)}h3 small{font:400 12px system-ui;color:var(--servo-2)}
body.sing .st,body.sing #modes{display:none}body.sing #pan{max-width:none}  /* Sing: the keyboard gets the screen */
#kb{position:relative;height:calc(100% - 50px);min-height:160px;margin:0 0 6px;touch-action:none;user-select:none;-webkit-user-select:none}
#kb i{position:absolute;top:0;bottom:0;border:1px solid var(--line);border-radius:0 0 8px 8px;background:var(--shell);box-shadow:inset 0 -4px 0 rgba(31,32,35,.08)}
#kb i.b{bottom:40%;background:var(--servo);border-color:var(--servo);z-index:1}
#kb i.on{background:var(--pla)}#kb i.b.on{background:var(--pla-d)}
#kb i small{position:absolute;bottom:6px;left:0;right:0;text-align:center;font:700 11px var(--head);color:var(--servo-2);font-style:normal}
.songs{display:flex;flex-wrap:wrap;gap:6px;margin:4px 0 8px}.songs button{padding:7px 10px;border-radius:10px;font:700 13px var(--head);box-shadow:0 0 0 1px var(--line);background:var(--shell)}
.songs button.on{background:var(--pla);color:#fff}
.oc{display:flex;align-items:center;gap:10px;margin:0 0 10px}.oc .mb{flex:1;min-height:38px}.oc b{min-width:60px;text-align:center;font:800 15px var(--head)}
h2{margin:14px 0 4px;font:900 13px var(--head);letter-spacing:.08em;text-transform:uppercase;color:var(--pla-d)}h2:first-child{margin-top:2px}
.kv{display:grid;grid-template-columns:auto 1fr;gap:4px 14px;font-size:14px;margin-bottom:12px}.kv span{color:var(--servo-2)}.kv b{font-variant-numeric:tabular-nums;word-break:break-all}
.seg{display:flex;gap:3px;padding:3px;margin-bottom:8px;background:var(--wall);border-radius:999px}
.seg button{flex:1;padding:6px 2px;border-radius:999px;font-weight:700;font-size:13px;color:var(--servo-2)}.seg button.on{background:var(--rug);color:#fff}
.set{padding:6px 0 4px;border-bottom:1px solid var(--line)}
.set .hd{display:flex;align-items:baseline;gap:8px}.set .hd b{font:800 15px var(--head)}.set .hd output{margin-left:auto;font:700 15px var(--head);font-variant-numeric:tabular-nums}
.set .hd output.def{color:var(--servo-2)}
.set .rs{padding:2px 8px;border-radius:8px;font-size:12px;font-weight:700;color:var(--rug);box-shadow:0 0 0 1px var(--line)}.set .rs:disabled{visibility:hidden}
.map{margin:0 0 12px}.map summary{font:800 14px var(--head);cursor:pointer;padding:4px 0}.map p{margin:4px 0 0;font-size:12px;color:var(--servo-2)}
.set p{margin:0;font-size:12px;color:var(--servo-2)}
.trk{position:relative}.trk i{position:absolute;top:2px;width:2px;height:8px;background:var(--servo-2);pointer-events:none;transform:translateX(-1px)}
input[type=range]{width:100%;accent-color:var(--pla-d);height:32px;margin:0}
.row{display:flex;gap:6px;margin:6px 0 12px}.row .mb{flex:1}
#tabs{grid-area:tabs;display:grid;grid-auto-flow:column;grid-auto-columns:1fr;gap:4px;padding:6px 12px calc(6px + env(safe-area-inset-bottom))}
#tabs button{padding:7px 0;border-radius:12px;font:800 13px var(--head);color:var(--servo-2)}#tabs button span{display:block;font-size:18px}
#tabs button.on{background:var(--servo);color:#fff}
.st{display:flex;flex-direction:column;align-items:center;gap:2px;padding:8px;font:800 14px var(--head);color:var(--servo-2)}
.st small{font:400 11px system-ui}
.stick{position:relative;width:min(40vw,24vh,200px);aspect-ratio:1;border-radius:50%;background:var(--shell);box-shadow:0 0 0 1px var(--line),inset 0 0 0 10px var(--wall);touch-action:none}
.knob{position:absolute;left:30%;top:30%;width:40%;height:40%;border-radius:50%;background:var(--pla);box-shadow:inset 0 -5px 0 rgba(0,0,0,.15),0 6px 14px -6px rgba(31,32,35,.6);pointer-events:none}
#head .knob{background:var(--rug)}
#d0{grid-area:d}#h0{grid-area:h}
@media (hover:hover) and (pointer:fine){.keys{display:inline}}.keys{display:none}
</style></head><body>
<header id="top"><h1>XL-Duck</h1><span class="pill" id="mode">…</span><button class="pill" id="hl" aria-label="health"><span class="dot" id="lk"></span><span id="vb">-- V</span></button><button id="limp">LIMP</button></header>
<div id="bans"><div class="ban" id="off">No link to the duck. Is this device on the <b>xl-duck</b> Wi-Fi and the duck switched on?</div>
<div class="ban" id="warn"></div></div>
<nav id="modes"><button class="mb" id="stance">Stance<small>hold</small></button><button class="mb" id="sit">Sit<small>hold</small></button><button class="mb" id="walk">Walk<small>hold</small></button><button class="mb" id="skate">Skate<small>hold</small></button></nav>
<main id="pan">
<section id="drive" class="on"><canvas id="view"></canvas><div class="cap">drag to turn the view<span class="keys"> · keys: WASD drive, IJKL head, space limp</span></div><div id="anims"></div></section>
<section id="health"><h2>Status</h2><div class="kv"><span>mode</span><b id="k_mode">--</b><span>tilt</span><b id="k_tilt">--</b><span>gyro</span><b id="k_gyro">--</b>
<span>step</span><b id="k_step">--</b><span>imu err</span><b id="k_imu">--</b><span>servo volt</span><b id="k_v">--</b><span>servo temp</span><b id="k_t">--</b><span>servos</span><b id="k_warn">ok</b><span>controller</span><b id="k_pad">--</b></div>
<div class="row"><button class="mb" id="pair">Pair controller</button></div>
<details class="map"><summary>Controller buttons</summary><div class="kv"><span>Left stick ↕</span><b>walk forward / back</b><span>Left stick ↔</span><b>turn</b><span>Right stick ↕</span><b>head pitch</b><span>Right stick ↔</span><b>head yaw</b><span>RT (ZR) held + left stick</span><b>body tilt (walk mode, standing); RT further = crouch</b><span>LB / RB</span><b>head roll</b><span>LT (ZL)</span><b>beak open while held</b><span>B</span><b><b>Limp</b></b><span>A</span><b>Walk</b><span>X</span><b>Stance</b><span>Y</span><b>Sit</b><span>Start (+)</span><b>Skate</b><span>D-pad ↑ ↓ ← →</span><b>Nod, Shake, Look around, Happy</b><span>Select (−)</span><b>Quack</b><span>Right stick click</span><b>Surprised</b></div><p>Xbox positions (on the X05 in Switch mode go by position, not the letters). Full stick = Stick top speed (Tune). From Limp, hold a mode button 0.6 s. Pair: tap Pair controller, then hold the pad's HOME until it flashes.</p></details>
<h2>Servos</h2><div class="seg" id="metric"><button data-m="ld" class="on">load</button><button data-m="t">temp</button><button data-m="v">volt</button></div><div id="chips"></div>
<h2>Highest servo voltage <small id="vnow" style="text-transform:none;letter-spacing:0;font:400 12px system-ui;color:var(--servo-2)"></small></h2><canvas id="vg" style="display:block;width:100%;height:170px"></canvas></section>
<section id="tune"></section>
<section id="sing"><div id="kb" title="hold keys · up to 4 at once · slide between them"></div>
<div class="row oc"><button class="mb" id="ocd">◀ Lower</button><b id="ocv"></b><button class="mb" id="ocu">Higher ▶</button></div>
<div class="row oc"><button class="mb" id="tro">−oct</button><button class="mb" id="trd">−1</button><b id="trv">0</b><button class="mb" id="tru">+1</button><button class="mb" id="trO">+oct</button></div>
<div class="row oc"><button class="mb" id="spd">− slower</button><b id="spv">100%</b><button class="mb" id="spu">faster +</button></div>
<h2>Duck solos</h2><div id="solos" class="songs"></div><h2>Full arrangements</h2><div id="songs" class="songs"></div><div id="synth"></div></section>
</main>
<nav id="tabs"><button data-t="drive" class="on"><span>🕹️</span>Drive</button><button data-t="health"><span>❤️</span>Health</button><button data-t="tune"><span>🎛️</span>Tune</button><button data-t="sing"><span>🎹</span>Sing</button></nav>
<div class="st" id="d0"><div id="dst" class="stick"><div class="knob"></div></div>Drive<small>fwd / turn</small></div>
<div class="st" id="h0"><div id="head" class="stick"><div class="knob"></div></div>Head<small>pitch / yaw</small></div>
<script>
const $=id=>document.getElementById(id), S={}, all=q=>document.querySelectorAll(q);
for(const g of["gesturestart","gesturechange"])document.addEventListener(g,e=>e.preventDefault());  // no pinch zoom (iOS ignores user-scalable)
// body tree of sim/xl_duck_rx.xml (trunk frame: x forward, y left, z up; m), servo id, direction (servo_map.json)
const B=[["trunk",-1,[0,0,0]],
["l hip yaw",0,[0,.025,0],[0,0,-1],43,1],["l hip roll",1,[0,0,-.02],[1,0,0],12,1],["l hip pitch",2,[0,.051,0],[0,-1,0],51,-1],
["l knee",3,[-.057,0,-.041],[0,-1,0],11,1],["l ankle",4,[0,-.015,-.067],[0,-1,0],33,1],
["r hip yaw",0,[0,-.025,0],[0,0,-1],22,1],["r hip roll",6,[0,0,-.02],[1,0,0],61,1],["r hip pitch",7,[0,-.051,0],[0,1,0],41,-1],
["r knee",8,[-.057,0,-.041],[0,1,0],52,1],["r ankle",9,[0,.015,-.067],[0,1,0],53,1],
["neck",0,[.026,.02,.069],[0,1,0],71,-1],["head pitch",11,[0,0,.08],[0,1,0],63,1],["head yaw",12,[0,-.02,.031],[0,0,1],62,1],
["head roll",13,[-.025,0,.024],[1,0,0],21,1],["mouth",14,[.025,0,.009],[0,1,0],32,1]];
const EXTRA=[[5,[-.03,0,-.035],[.05,0,-.035]],[10,[-.03,0,-.035],[.05,0,-.035]],[15,[0,0,0],[.045,0,-.01]]];  // feet, beak
const UNIT=0.2933*Math.PI/180;
const mul=(A,C)=>A.map((r,i)=>[0,1,2].map(j=>r[0]*C[0][j]+r[1]*C[1][j]+r[2]*C[2][j]));
const app=(R,v)=>R.map(r=>r[0]*v[0]+r[1]*v[1]+r[2]*v[2]);
function rot(a,t){const[x,y,z]=a,c=Math.cos(t),s=Math.sin(t),C=1-c;
 return[[c+x*x*C,x*y*C-z*s,x*z*C+y*s],[y*x*C+z*s,c+y*y*C,y*z*C-x*s],[z*x*C-y*s,z*y*C+x*s,c+z*z*C]]}
let D=null, metric="ld", yaw=Math.PI, elev=0.15, mode="";  // default view: head-on from the front, slightly above (drag to orbit)
all("#metric button").forEach(b=>b.onclick=()=>{metric=b.dataset.m;all("#metric button").forEach(x=>x.classList.toggle("on",x===b));draw();chips()});
function tab(t){document.body.classList.toggle("sing",t=="sing");all("#tabs button").forEach(b=>{const on=b.dataset.t==t;b.classList.toggle("on",on);$(b.dataset.t).classList.toggle("on",on)});
 try{localStorage.tab2=t}catch(e){}draw();vgraph()}
all("#tabs button").forEach(b=>b.onclick=()=>tab(b.dataset.t));$("hl").onclick=()=>tab("health");
const M={ld:{f:v=>Math.abs(v)/1023,s:v=>`${Math.round(Math.abs(v)/10.23)}%`},t:{f:v=>(v-30)/45,s:v=>`${v}°C`},v:{f:v=>(150-v)/30,s:v=>`${(v/10).toFixed(1)}V`}};
function col(x){x=Math.max(0,Math.min(1,x));return`hsl(${120*(1-x)},70%,52%)`}
function draw(){
 const cv=$("view"),W=cv.width=cv.clientWidth*devicePixelRatio,H=cv.height=cv.clientHeight*devicePixelRatio,g=cv.getContext("2d");
 g.clearRect(0,0,W,H); if(!D||!W) return;
 const idx={};D.id.forEach((id,i)=>idx[id]=i);
 const[gx,gy,gz]=D.g, roll=Math.atan2(-gy,-gz), pitch=Math.atan2(gx,Math.hypot(gy,gz));  // trunk from gravity; yaw 0
 const R0=mul(rot([0,1,0],pitch),rot([1,0,0],roll)), P=[], R=[];
 B.forEach((b,i)=>{if(i==0){R[0]=R0;P[0]=[0,0,0];return}
  const k=idx[b[4]], q=k==null?0:b[5]*(D.p[k]-512)*UNIT;
  P[i]=P[b[1]].map((x,j)=>x+app(R[b[1]],b[2])[j]); R[i]=mul(R[b[1]],rot(b[3],q))});
 const Cv=mul(rot([1,0,0],-elev),rot([0,0,1],-yaw)), sc=Math.min(W,H)/0.5;
 const pr=v=>{const c=app(Cv,[v[0],v[1],v[2]-0.03]);return[W/2+c[1]*-sc,H/2-c[2]*sc,c[0]]};
 const segs=[];
 B.forEach((b,i)=>{if(i>0)segs.push([pr(P[b[1]]),pr(P[i]),"#55585e"])});
 EXTRA.forEach(([i,a,c])=>segs.push([pr(P[i].map((x,j)=>x+app(R[i],a)[j])),pr(P[i].map((x,j)=>x+app(R[i],c)[j])),"#f39a2b"]));
 g.lineCap="round";
 segs.sort((a,b)=>(b[0][2]+b[1][2])-(a[0][2]+a[1][2])).forEach(([a,b2,c])=>{g.strokeStyle=c;g.lineWidth=6*devicePixelRatio;
  g.beginPath();g.moveTo(a[0],a[1]);g.lineTo(b2[0],b2[1]);g.stroke()});
 const tr=pr(P[0]);g.fillStyle="#1f2023";g.beginPath();g.arc(tr[0],tr[1],0.035*sc,0,7);g.fill();
 const hd=pr(P[14].map((x,j)=>x+app(R[14],[0.01,0,0.02])[j]));g.fillStyle="#2c4570";g.beginPath();g.arc(hd[0],hd[1],0.03*sc,0,7);g.fill();
 g.strokeStyle="#fff";g.lineWidth=2*devicePixelRatio;
 B.forEach((b,i)=>{if(!i)return;const k=idx[b[4]],p=pr(P[i]);
  g.fillStyle=k==null?"#888":!D.on[k]?"#a6f":col(M[metric].f(D[metric][k]));
  g.beginPath();g.arc(p[0],p[1],7*devicePixelRatio,0,7);g.fill();g.stroke()});
}
{let last=null;const cv=$("view");  // orbit by dragging the view
 cv.addEventListener("pointerdown",e=>{cv.setPointerCapture(e.pointerId);last=[e.clientX,e.clientY]});
 cv.addEventListener("pointermove",e=>{if(!last)return;yaw-=(e.clientX-last[0])*0.01;elev=Math.max(-1.4,Math.min(1.4,elev+(e.clientY-last[1])*0.01));last=[e.clientX,e.clientY];draw()});
 cv.addEventListener("pointerup",()=>last=null);cv.addEventListener("pointercancel",()=>last=null);}
function chips(){if(!D||!$("health").classList.contains("on"))return;
 $("chips").innerHTML=B.slice(1).map(b=>{const k=D.id.indexOf(b[4]);if(k<0)return"";
  return`<div style="background:${!D.on[k]?"#a6f":col(M[metric].f(D[metric][k]))}">${b[0]}<b>${M[metric].s(D[metric][k])}</b></div>`}).join("")}
// sticks: pointer (touch / mouse) or keys; zeroed when the page hides or loses focus
const K=new Set();
for(const id of["dst","head"]){const el=$(id),k=el.querySelector(".knob"),s=S[id]={x:0,y:0,p:false,k};
 const mv=e=>{const r=el.getBoundingClientRect(),R=r.width/2;let x=(e.clientX-r.left-R)/R,y=(e.clientY-r.top-R)/R;
  const m=Math.hypot(x,y);if(m>1){x/=m;y/=m}s.x=x;s.y=y;s.p=true;knob(s,el)};
 const up=()=>{s.x=s.y=0;s.p=false;knob(s,el)};
 el.addEventListener("pointerdown",e=>{el.setPointerCapture(e.pointerId);mv(e)});
 el.addEventListener("pointermove",e=>{if(el.hasPointerCapture(e.pointerId))mv(e)});
 el.addEventListener("pointerup",up);el.addEventListener("pointercancel",up);s.up=up;}
function knob(s,el){const R=el.getBoundingClientRect().width/2;s.k.style.transform=s.x||s.y?`translate(${s.x*R*.6}px,${s.y*R*.6}px)`:""}
const KD={w:["dst","y",-1],arrowup:["dst","y",-1],s:["dst","y",1],arrowdown:["dst","y",1],a:["dst","x",-1],arrowleft:["dst","x",-1],d:["dst","x",1],arrowright:["dst","x",1],
 i:["head","y",-1],k:["head","y",1],j:["head","x",-1],l:["head","x",1]};
function keys(){for(const id of["dst","head"]){const s=S[id];if(s.p)continue;s.x=s.y=0;
 for(const c of K){const m=KD[c];if(m&&m[0]==id)s[m[1]]+=m[2]}const n=Math.hypot(s.x,s.y);if(n>1){s.x/=n;s.y/=n}knob(s,$(id))}}
addEventListener("keydown",e=>{if(e.target.tagName=="INPUT"||e.ctrlKey||e.metaKey||e.altKey)return;const c=e.key.toLowerCase();
 if(c==" "){e.preventDefault();act="o";return}if(KD[c]){e.preventDefault();K.add(c);keys()}});
addEventListener("keyup",e=>{K.delete(e.key.toLowerCase());keys()});
const stop=()=>{K.clear();S.dst.up();S.head.up()};addEventListener("blur",stop);document.addEventListener("visibilitychange",()=>{if(document.hidden)stop()});
// modes: Limp one tap; the others need a 0.6 s hold while limp (keyboard Enter / Space on the button is deliberate)
let act="",pairSend=false;$("limp").onclick=()=>act="o";
for(const[id,c]of[["stance","s"],["sit","k"],["walk","w"],["skate","K"]]){const b=$(id);let tm=null,held=false;
 const clr=()=>{clearTimeout(tm);b.classList.remove("arm")};
 b.onclick=e=>{if(!held&&(mode!="limp"||e.detail===0))act=c;held=false};  // the click ending a hold doesn't send twice
 b.addEventListener("pointerdown",()=>{held=false;if(mode!="limp")return;b.classList.add("arm");tm=setTimeout(()=>{act=c;held=true;clr()},600)});
 for(const ev of["pointerup","pointerleave","pointercancel"])b.addEventListener(ev,clr)}
const BTN={hold:"stance",sit:"sit",walk:"walk",skate:"skate"};  // mode -> its button, lit
const dz=v=>Math.abs(v)<.08?0:v, f=v=>v.toFixed(2);
// head animations (firmware ANIMS order); a tap sends an=i once. Beak: hold to open
const AN=[["Nod","👍"],["Shake","🙅"],["Look around","👀"],["Curious","🤔"],["Surprised","😮"],["Sleepy","😴"],["Happy","😊"],["Wiggle","🐛"],["Quack","🦆"],["Bow","🙇"],["Bounce","🦘"],["Sway","🎶"]];let anSend=null,moSend=null,mcl=-2;
AN.forEach(([n,e],i)=>{const b=document.createElement("button");b.className="an";b.innerHTML=`<span>${e}</span>${n}`;b.onclick=()=>anSend=i;$("anims").append(b)});
{const b=document.createElement("button");b.className="an";b.id="beak";b.hidden=true;b.innerHTML="<span>🗣️</span>Hold beak";$("anims").append(b);
 b.addEventListener("pointerdown",()=>{moSend=28;b.classList.add("on")});
 for(const ev of["pointerup","pointerleave","pointercancel"])b.addEventListener(ev,()=>{if(b.classList.contains("on")){moSend=mcl;b.classList.remove("on")}})}
// Tune: [key sent / status field, label, help, min, max, step, default, slider->sent, status->slider, slider->text, group]. vmax stays on this device.
const id_=v=>+v, off80=v=>+v>=80?0:+v, off80r=v=>v||80, offTxt=v=>+v>=80?"off":(v/10).toFixed(1);
const T=[["Walk"],
 ["vm","Stick top speed","m/s at full stick, page and gamepad (walk caps at 0.4, skate 0.6)",5,60,5,20,id_,id_,v=>(v/100).toFixed(2)],
 ["bk","Backward max","m/s · 0 = stick back stands",0,40,5,0,id_,id_,v=>(v/100).toFixed(2)],
 ["tm","Turn rate max","rad/s",20,100,5,100,id_,id_,v=>(v/100).toFixed(2)],
 ["nt","Neck trim","deg forward · levels the head while walking",0,20,1,0,id_,id_,v=>v+"°"],
 ["Legs"],
 ["cs","Stiffness","compliance slope · 32 = trained, lower = stiffer",4,7,1,5,v=>1<<v,v=>Math.round(Math.log2(v)),v=>1<<v],
 ["js","Speed cap","rad/s",30,80,5,50,off80,off80r,offTxt],
 ["cm","Dead band","counts (0.29° each) · legs + neck",0,8,1,2,id_,id_,v=>v],
 ["Head"],
 ["hs","Stick speed","°/s",20,200,10,90,id_,id_,v=>v+"°/s"],
 ["hcs","Stiffness","compliance slope · 32 = default (yaw 2x)",4,7,1,5,v=>1<<v,v=>Math.round(Math.log2(v)),v=>1<<v],
 ["hjs","Speed cap","rad/s",10,80,5,80,off80,off80r,offTxt],
 ["hcm","Dead band","counts (0.29° each)",0,8,1,2,id_,id_,v=>v],
 ["Sound"],
 ["vol","Volume","% · quacks with the mouth and the animations",0,100,5,40,id_,id_,v=>v+"%"],
 ["Synth","synth"],
 ["sa","Attack","ms · how fast a note swells in",10,250,5,60,id_,id_,v=>v+" ms"],
 ["sr","Release","ms · how fast it dies away after the key",10,250,5,60,id_,id_,v=>v+" ms"],
 ["ss","Scoop","% · the duck's slide up into the note",0,100,5,100,id_,id_,v=>v+"%"],
 ["sv","Vibrato","% pitch wobble",0,50,1,0,id_,id_,v=>(v/10).toFixed(1)+"%"],
 ["sb","Breath","% noise in the voice",0,100,5,0,id_,id_,v=>v+"%"],
 ["st","Tone","dark ↔ bright · 50 = the duck as measured",0,100,5,50,id_,id_,v=>v]];
const SEND={};
let box="tune";  // a header ["name","id"] sends what follows to that element (the Sing tab's synth knobs)
for(const t of T){if(t.length<=2){if(t[1])box=t[1];$(box).insertAdjacentHTML("beforeend",`<h2>${t[0]}</h2>`);continue}
 const[k,l,h,lo,hi,st,df,tx,,show]=t,d=document.createElement("div");d.className="set";
 d.innerHTML=`<div class="hd"><b>${l}</b><output></output><button class="rs">reset</button></div><div class="trk"><input type="range" min="${lo}" max="${hi}" step="${st}" value="${df}" aria-label="${l}"><i style="left:calc(10px + (100% - 20px)*${(df-lo)/(hi-lo)})" title="default"></i></div><p>${h}</p>`;
 const inp=d.querySelector("input"),o=d.querySelector("output"),rs=d.querySelector(".rs");
 t.ui=v=>{inp.value=v;o.textContent=show(v);o.classList.toggle("def",+v==df);rs.disabled=+v==df};t.inp=inp;
 const set=v=>{t.ui(v);SEND[k]=tx(v)};
 inp.oninput=()=>set(inp.value);rs.onclick=()=>set(df);$(box).append(d);
 t.ui(df)}
const vmT=T.find(t=>t[0]=="vm");
$("tune").insertAdjacentHTML("beforeend",`<h2>Robot</h2><div class="row"><button class="mb" id="cal">Cal IMU</button><button class="mb" id="lvl">Level</button><button class="mb" id="lvf">Level flat</button></div><p><a href="/update" style="color:inherit">Firmware update (upload duck.ino.bin)</a></p>`);
$("cal").onclick=()=>act="c";$("lvl").onclick=()=>{if(confirm("Robot in Stance on flat ground, still?"))act="v"};$("lvf").onclick=()=>{if(confirm("Robot limp, trunk resting flat on the hip yaw servos (hard floor), held still?"))act="V"};
$("pair").onclick=()=>pairSend=true;
if(navigator.serviceWorker)navigator.serviceWorker.register('/sw.js').catch(()=>{});  // home-screen install (Android)
// Sing: a 2-octave keyboard; each finger (pointer) holds one note, sliding moves it. The held set goes out at once
// (/n) and with every tick while on this tab (the robot lets go of notes not refreshed for 0.6 s)
let oct=4;const KP={},KN=25;
function kbBuild(){const kb=$("kb");kb.innerHTML="";const W=[0,2,4,5,7,9,11],nw=15;let wi=0;
 for(let i=0;i<KN;i++){const n=12*(oct+1)+i,pc=i%12,k=document.createElement("i");k.dataset.n=n;
  if(W.includes(pc)){k.style.left=`${wi*100/nw}%`;k.style.width=`${100/nw}%`;if(pc==0)k.innerHTML=`<small>C${oct+Math.floor(i/12)}</small>`;wi++}
  else{k.className="b";k.style.left=`${(wi-.32)*100/nw}%`;k.style.width=`${64/nw}%`}
  kb.append(k)}
 $("ocv").textContent=`C${oct}–C${oct+2}`;kbShow()}
function kbHeld(){return[...new Set(Object.values(KP))].slice(0,4)}
function kbShow(){const h=kbHeld();all("#kb i").forEach(k=>k.classList.toggle("on",h.includes(+k.dataset.n)))}
function kbSend(){kbShow();fetch(`/n?h=${kbHeld().join(",")}&s=${Date.now()%1e9}`,{cache:"no-store"}).catch(()=>{})}
function kbAt(e){const el=document.elementFromPoint(e.clientX,e.clientY);return el&&el.closest&&el.closest("#kb i")?+el.closest("#kb i").dataset.n:null}
{const kb=$("kb");
 kb.addEventListener("pointerdown",e=>{e.preventDefault();const n=kbAt(e);if(n==null)return;kb.setPointerCapture(e.pointerId);KP[e.pointerId]=n;kbSend()});
 kb.addEventListener("pointermove",e=>{if(!(e.pointerId in KP))return;const n=kbAt(e);if(n!=null&&n!==KP[e.pointerId]){KP[e.pointerId]=n;kbSend()}});
 for(const ev of["pointerup","pointercancel","lostpointercapture"])kb.addEventListener(ev,e=>{if(e.pointerId in KP){delete KP[e.pointerId];kbSend()}});
 $("ocd").onclick=()=>{if(oct>2){oct--;kbBuild()}};$("ocu").onclick=()=>{if(oct<5){oct++;kbBuild()}};kbBuild()}
// Songs (popm's): tap to play, tap the playing one to stop
// Duck solos: one melody line (melody only: the top part's highest notes); the rest: every part. Tap the playing one to stop
let songSend=null,songNow=-1,melSend=null,melNow=0,trNow=0,trSend=null,trT=0;
let spNow=100,spSend=null,spT=0;const spShow=v=>$("spv").textContent=`speed ${v}%`;spShow(100);
for(const[id,dv]of[["spd",-10],["spu",10]])$(id).onclick=()=>{spNow=Math.max(30,Math.min(200,spNow+dv));spSend=spNow;spT=Date.now();spShow(spNow)};
const trShow=v=>$("trv").textContent=`transpose ${v>0?"+":""}${v}`;trShow(0);
for(const[id,dv]of[["tro",-12],["trd",-1],["tru",1],["trO",12]])$(id).onclick=()=>{trNow=Math.max(-24,Math.min(24,trNow+dv));trSend=trNow;trT=Date.now();trShow(trNow)};
const SOLO=["flute_partita_allemande","flute_partita_corrente","flute_partita_sarabande","flute_partita_bourree_anglaise",
 "air_g_string","sheep_may_safely_graze","menuet_g","musette_d","goldberg_aria","partita3_menuet1","partita3_bourree",
 "gavotte_en_rondeau","wachet_auf","ein_feste_burg","nun_danket_alle_gott","jesu_meine_freude"];
const nice=n=>n.replace(/^flute_partita_/,"flute: ").replace(/_/g," ").replace(/\b(var)(\d+)/,"var. $2");
fetch("/songs").then(r=>r.json()).then(L=>{
 const add=(i,m,box)=>{const b=document.createElement("button");b.dataset.i=i;b.dataset.m=m;b.textContent=nice(L[i]);
  b.onclick=()=>{const on=songNow==i&&melNow==m;songSend=on?-1:i;melSend=m};$(box).append(b)};
 SOLO.forEach(n=>{const i=L.indexOf(n);if(i>=0)add(i,1,"solos")});
 L.forEach((n,i)=>{if(!n.startsWith("flute_partita"))add(i,0,"songs")})}).catch(()=>{});
let fails=0;
async function tick(){
 const d=S.dst,h=S.head;let q=`vx=${f(-dz(d.y)*vmT.inp.value/100)}&wz=${f(-dz(d.x))}&hp=${f(dz(h.y))}&hy=${f(-dz(h.x))}`+(act?`&a=${act}`:"")+(moSend!=null?`&mo=${moSend}`:"")+(anSend!=null?`&an=${anSend}`:"")+(pairSend?"&pair=1":"")+(songSend!=null?`&song=${songSend}`:"")+(melSend!=null?`&mel=${melSend}`:"")+(trSend!=null?`&tr=${trSend}`:"")+(spSend!=null?`&sp=${spSend}`:"");pairSend=false;songSend=melSend=trSend=spSend=null;
 for(const k in SEND)q+=`&${k}=${SEND[k]}`;for(const k in SEND)delete SEND[k];
 if($("sing").classList.contains("on"))q+=`&h=${kbHeld().join(",")}&s=${Date.now()%1e9}`;act="";moSend=anSend=null;
 try{const r=D=await(await fetch("/c?"+q,{cache:"no-store"})).json();
  for(const t of T)if(t[8]&&r[t[0]]!=null&&document.activeElement!==t.inp)t.ui(t[8](r[t[0]]));
  if(r.mcl!=null)mcl=r.mcl;if(r.tr!=null&&Date.now()-trT>1000){trNow=r.tr;trShow(trNow)}if(r.sp!=null&&Date.now()-spT>1000){spNow=r.sp;spShow(spNow)}if(r.song!=null){songNow=r.song;melNow=r.mel;all(".songs button").forEach(b=>b.classList.toggle("on",+b.dataset.i==songNow&&+b.dataset.m==melNow))}$("beak").hidden=!r.mok;
  fails=0;document.body.classList.remove("off");
  const tilt=Math.atan2(Math.hypot(r.g[0],r.g[1]),-r.g[2])*180/Math.PI;  // from x, y: g arrives with 2 decimals
  const vs=r.v.filter(x=>x>0), ts=r.t.filter(x=>x>0);  // a servo that didn't answer reads 0
  const vmin=vs.length?Math.min(...vs)/10:0, tmax=ts.length?Math.max(...ts):0;
  $("lk").style.background=!vs.length||r.warn||vmin<10.5||tmax>=70?"var(--red)":vmin<11.2||tmax>=60?"var(--amb)":"var(--ok)";  // health light
  const vr=vs.length?`${vmin.toFixed(1)}–${(Math.max(...vs)/10).toFixed(1)} V`:"-- V";
  mode=r.mode;$("mode").textContent=r.mode+(r.pad?" 🎮":"");$("k_mode").textContent=r.mode;
  $("k_pad").textContent=r.pad?`connected · battery ${r.padb}%`:r.pair?`pairing… ${r.pair} s: put the pad in its pairing mode`:"none";$("pair").disabled=!!r.pair;$("vb").textContent=vs.length?`${vmin.toFixed(1)} V`:"-- V";$("k_v").textContent=vr;
  all("#modes .mb").forEach(b=>b.classList.toggle("on",b.id==BTN[r.mode]));$("limp").classList.toggle("on",r.mode=="limp");document.body.classList.toggle("limp",r.mode=="limp");
  $("k_tilt").textContent=`${tilt.toFixed(0)}°`;$("k_gyro").textContent=r.w.map(f).join("  ");
  $("k_step").textContent=`${(r.bus/1000).toFixed(1)} ms`;$("k_imu").textContent=r.imu_err;
  $("k_t").textContent=ts.length?`max ${tmax}°C`:"--";
  $("k_warn").textContent=r.warn||"ok";$("warn").textContent=r.warn?`SERVOS (id:torque/limit/err) ${r.warn}`:"";
  document.body.classList.toggle("warn",!!r.warn);
  if(vs.length){const t=Date.now();VH.push([t,Math.max(...vs)/10]);while(VH[0][0]<t-VWIN)VH.shift()}
  draw();chips();vgraph();
 }catch(e){mode="";$("mode").textContent="no link";$("lk").style.background="var(--red)";if(++fails>2)document.body.classList.add("off")}
 setTimeout(tick,100)}
const VH=[],VWIN=120e3;  // Health: highest of the servo voltages per poll, last 2 min (this device only)
function vgraph(){
 if(!$("health").classList.contains("on"))return;
 const cv=$("vg"),p=devicePixelRatio,W=cv.width=cv.clientWidth*p,H=cv.height=cv.clientHeight*p,g=cv.getContext("2d");
 g.clearRect(0,0,W,H);if(!VH.length||!W)return;
 const ys=VH.map(x=>x[1]),now=Date.now();let lo=Math.min(...ys),hi=Math.max(...ys);
 const mid=(lo+hi)/2,half=Math.max(0.5,(hi-lo)/2+0.2);lo=mid-half;hi=mid+half;
 const L=40*p,Bm=18*p,X=t=>L+(W-L)*(1-(now-t)/VWIN),Y=v=>(H-Bm)*(hi-v)/(hi-lo);
 g.font=`${11*p}px system-ui`;g.fillStyle=g.strokeStyle="#8a8f98";g.lineWidth=p;
 for(let v=Math.ceil(lo*2)/2;v<=hi;v+=0.5){g.globalAlpha=.3;g.beginPath();g.moveTo(L,Y(v));g.lineTo(W,Y(v));g.stroke();g.globalAlpha=1;g.fillText(v.toFixed(1),2*p,Math.max(11*p,Y(v)+4*p))}
 for(let s=0;s<=120;s+=30)g.fillText(s?`-${s}s`:"now",X(now-s*1e3)-(s?14:22)*p,H-4*p);
 g.strokeStyle="#e0533d";g.lineWidth=2*p;g.beginPath();VH.forEach(([t,v],i)=>i?g.lineTo(X(t),Y(v)):g.moveTo(X(t),Y(v)));g.stroke();
 $("vnow").textContent=`${ys[ys.length-1].toFixed(1)} V now · ${Math.min(...ys).toFixed(1)}–${Math.max(...ys).toFixed(1)} V in 2 min`}
try{if(localStorage.tab2&&$(localStorage.tab2))tab(localStorage.tab2)}catch(e){}
addEventListener("resize",draw);tick();
</script></body></html>)HTML";

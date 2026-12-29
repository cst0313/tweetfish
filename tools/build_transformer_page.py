"""Compose looped-transformer/web/play.html: the Tweetfish board (tools/play.html) around the network
(looped-transformer/web/template.html). One file, no server needed, works from file://.   Needs python-chess."""
import base64, json, sys
from pathlib import Path
import chess, chess.svg
R = Path(__file__).resolve().parent.parent; L = R / "looped-transformer"; sys.path.insert(0, str(L / "weights")); import png
h = (R / "tools/play.html").read_text(encoding="utf-8"); t = (L / "web/template.html").read_text(encoding="utf-8")
def cut(s, a, b): i = s.index(a); return s[i:s.index(b, i)]
def R1(a, b):
    global h
    assert h.count(a) == 1, (h.count(a), a[:80]); h = h.replace(a, b)
R1("<title>Tweetfish</title>", "<title>Loopfish</title>")
R1("<h1>Can you beat 300 characters of C?</h1>", "<h1>Can you beat 1,990 numbers?</h1>")
R1(cut(h, "<main>", "</main>"), (L / "web/play_text.html").read_text(encoding="utf-8"))
R1("</style>", """#net{position:relative;background:#000;border-radius:4px;overflow:hidden}#net img,#net canvas{display:block;width:100%;image-rendering:pixelated}#net canvas{position:absolute;inset:0;height:100%}
#now{font-size:.88rem;color:var(--dim);margin:8px 0 14px;font-variant-numeric:tabular-nums}.plus{color:#4f7fc4;font-weight:650}.minus{color:#c9691a;font-weight:650}
@media(prefers-color-scheme:dark){.plus{color:#8cb2ec}.minus{color:#e98631}}
@media(min-width:900px){body{display:grid;grid-template-columns:auto minmax(0,460px);gap:clamp(24px,4vw,56px);justify-content:center;padding:0 20px}.game{width:min(600px,100svh - 136px,54vw);margin:0;position:sticky;top:0;align-self:start;padding-top:10px}main{width:auto;margin:0;padding-top:22px}.game:has(#win:not([hidden])){position:static}}
</style>""")
# the server's five calls, answered inside the page
R1(cut(h, "async function api(path,body){", "function pieces(fen)"), cut(t, "function decodePNG", "const bytes=") + """
const bytes=Uint8Array.from(atob("__PNG__"),c=>c.charCodeAt(0)),NET=new Net(bytes).compile(),depthFor=b=>b.filter(p=>p).length<11?3:2;   // fewer pieces, fewer loops: look deeper
let Q=null;
const board64=b=>{let r=[];for(let y=7;y>=0;y--){let s="",e=0;for(let x=0;x<8;x++){const p=b[y*8+x];if(!p){e++;continue}s+=(e||"")+(p>0?" PNBRQK":" pnbrqk")[Math.abs(p)];e=0}r.push(s+(e||""))}return r.join("/")};
const parse=u=>["abcdefgh".indexOf(u[0])+8*(u[1]-1),"abcdefgh".indexOf(u[2])+8*(u[3]-1),u[4]?" nbrq".indexOf(u[4])+1:0],join=m=>sqn(m[0])+sqn(m[1])+(m[2]?" nbrq"[m[2]-1]:"");
function advance(m){const s=Q.st,p=Math.abs(s.b[m[0]]);Q.half=p===1||s.b[m[1]]?0:Q.half+1;Q.st=make(s,m);Q.moves.push(join(m));const k=board64(Q.st.b)+Q.st.white+Q.st.cr+(legal(Q.st).some(x=>x[1]===Q.st.ep)?Q.st.ep:"");Q.seen[k]=(Q.seen[k]||0)+1;Q.same=Q.seen[k]}
function open_(white,moves){Q={id:"local",white,moves:[],st:fromFEN(START),half:0,seen:{},same:0,bad:null};for(const u of moves)advance(parse(u))}
function view(){const s=Q.st,ms=legal(s),chk=attacked(s.b,s.b.indexOf(s.white?6:-6),s.white?-1:1),men=s.b.filter(p=>p&&Math.abs(p)!==6);let result=null,how=null;
  if(Q.bad){result="win";how="illegal move"}else if(!ms.length){result=chk?(s.white===Q.white?"loss":"win"):"draw";how=chk?"checkmate":"stalemate"}else if(Q.same>2){result="draw";how="repetition"}else if(Q.half>99){result="draw";how="the 50-move rule"}else if(!men.length||men.length===1&&[2,3].includes(Math.abs(men[0]))){result="draw";how="too few pieces"}
  const mine=!result&&s.white===Q.white,l=Q.moves[Q.moves.length-1];return{id:"local",fen:board64(s.b),white:Q.white,mine,last:l?l.slice(0,4):null,check:chk?sqn(s.b.indexOf(s.white?6:-6)):null,legal:mine?ms.map(join):[],turns:(Q.moves.length+(Q.white?1:0))>>1,result,how,bad:Q.bad}}
async function api(path,body){
  if(path==="/api/new")open_(body.white,[]);
  else if(path.startsWith("/api/game/")){const q=JSON.parse(keep.get("loop")||"null");if(!q)throw Error("none");open_(q.white,q.moves)}
  else if(path==="/api/move")advance(parse(body.move));
  else if(path==="/api/reply"){const q=Q,m=await search();if(q!==Q)return view();const ok=m&&legal(Q.st).some(x=>x.join()===m.join());if(ok)advance(m);else Q.bad=m?join(m):"0000"}
  keep.set("loop",JSON.stringify({white:Q.white,moves:Q.moves}));return view()}
""")
# the search itself, drawn while it runs
R1(cut(h, "/* ---------- while the engine thinks", "/* moves the player may enter now"), """/* ---------- the network, one loop iteration at a time: slow enough to follow at first, then faster ---------- */
const cv=$("fire"),cx=cv.getContext("2d"),glow=new Float32Array(NET.h);cv.width=NET.w;cv.height=NET.h;$("weights").src="data:image/png;base64,"+btoa(Array.from(bytes,c=>String.fromCharCode(c)).join(""));
let turn=0;const halt=()=>{turn++;$("lines").replaceChildren()},animate=()=>{};
const PHASE={SEL:"picking a piece",NXT:"picking a square",TRY:"trying the move",C1:"checking castling",C2:"checking castling",END:"going back up",HLT:"done"};
function paint(fade){cx.clearRect(0,0,cv.width,cv.height);let any=0;for(let y=0;y<NET.h;y++){glow[y]=Math.max(fade?0:NET.fired[y]*.8,glow[y]*.8);if(glow[y]>.03){any=1;cx.fillStyle=`rgba(240,207,101,${glow[y]*.5})`;cx.fillRect(0,y,cv.width,1)}}return any}
function search(){return new Promise(done=>{const me=++turn;NET.load(Q.st,depthFor(Q.st.b));let t0=performance.now(),last=0,carry=0;const g=k=>NET.get(k),next=f=>document.hidden?setTimeout(()=>f(performance.now()),0):requestAnimationFrame(f);
  const xy=s=>G.white?[s%8+.5,7.5-(s>>3)]:[7.5-s%8,(s>>3)+.5];
  next(function frame(now){if(me!==turn)return done(null);const t=now-t0,end=performance.now()+10;let want=calm||document.hidden?1e9:t<500?+(now-last>55):Math.ceil(1.05**((t-500)/16)*2);if(want)last=now;
    while(want-->0&&!NET.done()&&performance.now()<end)NET.step();
    if(!calm){paint();const f=g("F"),s=g("T"),p=g("ply");if(f<64&&s<64&&(g("TRY")||g("NXT"))){const[x,y]=xy(f),[u,v]=xy(s),o=.55-.15*p;$("lines").innerHTML=`<g opacity="${o}"><line x1="${x}" y1="${y}" x2="${u}" y2="${v}" stroke-width=".1"/><circle cx="${u}" cy="${v}" r=".16"/></g>`}}
    $("now").textContent=`Loop ${NET.n.toLocaleString("en-US")}: ${PHASE[Object.keys(PHASE).find(k=>g(k)>0)]||""}`;
    if(!NET.done())return next(frame);
    $("lines").replaceChildren();$("now").textContent=`It looped ${NET.n.toLocaleString("en-US")} times to choose that move.`;(function out(){if(me===turn||turn===me+1)if(paint(1))requestAnimationFrame(out)})();done(NET.move())})})}
""")
R1('halt();G=g;const p=pre', 'G=g;const p=pre')
R1('keep.set("game",g.id);', ''); R1('const id=keep.get("game");if(id)try{G=await api("/api/game/"+id)}catch{}', 'try{G=await api("/api/game/")}catch{}')
R1('$("img").href=`/card/${G.id}.png`;', 'card();')
R1('const text=()=>"I beat Tweetfish!"', '''function card(){const c=document.createElement("canvas"),x=c.getContext("2d"),P=pieces(G.fen);c.width=1200;c.height=675;x.fillStyle="#f4f6f7";x.fillRect(0,0,1200,675);x.fillStyle="#17212b";x.font="700 84px Segoe UI,Helvetica,Arial,sans-serif";x.fillText("I beat",56,300);x.fillText("Loopfish!",56,390);x.fillStyle="#53626f";x.font="26px Segoe UI,Helvetica,Arial,sans-serif";x.fillText("A chess transformer nobody trained",56,452);
  const jobs=[];for(let r=8;r;r--)for(let f=0;f<8;f++){const s="abcdefgh"[f]+r,i=G.white?f:7-f,j=G.white?8-r:r-1,X=565+i*74,Y=40+j*74,hot=G.last&&(G.last.slice(0,2)===s||G.last.slice(2)===s);x.fillStyle=(f+r)%2?(hot?"#d9ae3c":"#7d93a6"):hot?"#f0cf65":"#ece5d3";x.fillRect(X,Y,74,74);if(P[s])jobs.push(new Promise(ok=>{const m=new Image;m.onload=()=>{x.drawImage(m,X+3,Y+3,68,68);ok()};m.onerror=ok;m.src="data:image/svg+xml,"+encodeURIComponent(PIECES[P[s]].replace("<svg ",'<svg width="68" height="68" '))}))}
  Promise.all(jobs).then(()=>c.toBlob(b=>{$("img").href=URL.createObjectURL(b)}))}
const text=()=>"I beat Loopfish!"''')
h = h.replace("Tweetfish", "Loopfish").replace("i-beat-tweetfish.png", "i-beat-loopfish.png")
P = {c + p: chess.svg.piece(chess.Piece.from_symbol(p.upper() if c == "w" else p)) for c in "wb" for p in "pnbrqk"}
h = h.replace("__PIECES__", json.dumps(P).replace("</", "<\\/")).replace("__URL__", '""').replace("__INV__", str(png.INV)).replace("__IO__", json.dumps(png.IO)).replace("__PNG__", base64.b64encode((L / "weights/R5_loopfish.png").read_bytes()).decode())
(L / "web/play.html").write_text(h, encoding="utf-8", newline="\n"); print("looped-transformer/web/play.html", len(h), "bytes")

// The page's own network code vs the compiled network: node verify/check_page.js [positions]
const fs=require("fs"),cp=require("child_process"),path=require("path"),R=path.join(__dirname,"..");
let src=fs.readFileSync(R+"/web/"+(process.argv[3]||"index")+".html","utf8").match(/<script>([\s\S]*)<\/script>/)[1];if(process.argv[3]==="play")src=src.slice(src.indexOf("function decodePNG"),src.indexOf("const board64="))+";module.exports={Net,bytes,fromFEN,legal,make,uci}";const mod={exports:{}};new Function("module","document",src.replace('"use strict";',"")).call(null,mod,undefined);
const{Net,bytes,fromFEN,legal,make,uci}=mod.exports;
const perft=(s,d)=>d?legal(s).reduce((a,m)=>a+perft(make(s,m),d-1),0):1;const K="r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq -";
const p=[perft(fromFEN("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -"),3),perft(fromFEN(K),3)];if(p+""!=="8902,97862")throw Error("perft "+p);
const EXE=process.argv[3]==="play"?"R5_loopfish":"R4_full";
{const a=new Net(bytes),c=new Net(bytes).compile(),S0=fromFEN(K);a.load(S0,2);c.load(S0,2);for(let i=0;i<1500;i++){a.step();c.step();const same=(x,y)=>{for(let j=0;j<x.length;j++)if(x[j]!==y[j])return false;return true};
  if(!same(a.G,c.G)||a.X.some((x,k)=>x&&!same(x,c.X[k]))||!same(a.fired,c.fired))throw Error("compiled step differs at iteration "+i)}console.log("compiled step identical for 1500 iterations")}
const n=+process.argv[2]||150,raw=fs.readFileSync(R+"/verify/data/000.bin"),N=new Net(bytes).compile(),step=Math.floor(raw.length/70/n);let bad=0,it=0,t=Date.now();
const pos=[...Array(n).keys()].map(i=>raw.subarray(i*step*70,i*step*70+70));
const out=cp.execFileSync(R+"/verify/bin/"+EXE+".exe",["2"],{input:Buffer.concat(pos),maxBuffer:1e8});
pos.forEach((q,i)=>{const s=new Int8Array(q);N.load({b:Array.from(s.subarray(0,64)),white:!!s[64],cr:Array.from(s.subarray(65,69)),ep:s[69]},2);while(!N.done())N.step();it+=N.n;
  const m=N.move(),v=m?((m[2]?m[2]-1:0)<<12|m[0]<<6|m[1]):-1;if(v!==out.readInt32LE(i*12)||N.n!==out.readInt32LE(i*12+8))bad++});
console.log(`perft ok; ${n} positions at depth 2, ${bad} differences; ${((Date.now()-t)/it*1000).toFixed(0)} us per iteration, non-zero weights ${N.nonzero}`);process.exit(bad?1:0);

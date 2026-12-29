// The animated search on the page must be the real one: same best move and score as engine.c.  node tests/check_animation.js <engine binary>
const fs=require("fs"),cp=require("child_process"),h=fs.readFileSync(__dirname+"/../tools/play.html","utf8"),m={exports:{}};
new Function("module",h.slice(h.indexOf("const PARTS="),h.indexOf("let show=0")))(m);const{setup,trace,PARTS,BASE}=m.exports;
if(PARTS.join("")!==fs.readFileSync(__dirname+"/../engine/engine.c","utf8"))throw Error("page source differs from engine.c");
const F=["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w","rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR b","r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w","r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b","8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w","6k1/5ppp/8/8/8/8/5PPP/3R2K1 w","4k3/8/8/3q4/8/8/3R4/n3K3 b"];
let bad=0,n=0;for(const f of F)for(const d of[1,2]){const out=cp.execFileSync(process.argv[2],{input:`position fen ${f}\ngo depth ${d}\nquit\n`,encoding:"utf8"}),D=+out.match(/depth (\d+)/)[1],cp_=+out.match(/cp (-?\d+)/)[1],mv=out.match(/bestmove (....)/)[1];
  const M=setup(f.split(" ")[0]),g=trace(M,f.endsWith("w")?1:-1,D+BASE,-1800000000,1800000000,D+BASE);let r;while(!(r=g.next()).done);const b=M.best[D+BASE],q=k=>"abcdefgh"[k%10]+((k/10|0)-1);n++;if(q(b>>8)+q(b&255)!==mv||Math.trunc(r.value/92594)!==cp_){bad++;console.log(f,D,q(b>>8)+q(b&255),r.value/92594,mv,cp_)}}
console.log(`${n-bad}/${n} searches identical`);process.exit(bad?1:0);

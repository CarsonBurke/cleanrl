// Arithmetic checks for AstraGapsAtLandings.md. Run with node. All states,
// kernels and commands are supplied, and the tests use only finite sums.
let count=0;
const errors={};
function close(key,a,b) {
    count++;
    const e=Math.abs(a-b)/Math.max(1,Math.abs(a),Math.abs(b));
    if(!(e<5e-10)) throw new Error(key+" "+a+" "+b);
    errors[key]=Math.max(errors[key]??0,e);
}
const le=(key,a,b)=>close(key,Math.max(a,b),b);
const arr=(n,f)=>Array.from({length:n},(_,i)=>f(i));
const sum=x=>x.reduce((a,b)=>a+b,0);
const dot=(x,y)=>sum(x.map((v,i)=>v*y[i]));
const weighted=(m,p)=>dot(p,m);
const plus=x=>Math.max(0,x);
for(const p of [[1,0,0],[.25,.25,.5],[0,0,1],[.1,.7,.2]]) for(const k of [1,2,17,99]){
    const a=[-1,0,1], F=x=>.87+x*.31, V=y=>(k-1)*Math.sin(y);
    const Q=x=>Math.cos(x*.4)*k+x, pay=x=>-x*.07+.3;
    const f=a.map(F), q=a.map(Q), r=a.map(pay), y=f.map(V);
    const miss=a.map((x,i)=>r[i]+y[i]-q[i]);
    const gap=weighted(q,p)-q[0], dr=weighted(r,p)-r[0];
    const lift=weighted(y,p)-y[0], m=weighted(miss,p);
    close("point gap",gap-miss[0]-dr,lift-m);
    const approxF=f.map((x,i)=>x+.15*(i-1)), approxR=r.map((x,i)=>x+.02*i);
    const eps=weighted(approxR,p)-weighted(r,p), d=weighted(f.map((x,i)=>Math.abs(x-approxF[i])),p);
    const predicted=weighted(approxF.map(V),p)-y[0]+weighted(approxR,p)-r[0];
    le("landing modulus",plus(Math.abs(gap-miss[0]-predicted)-eps-(k-1)*d),Math.abs(m));
}
for(const e of [.001,.4,1]){
    const outcomes=[-1,1].map(t=>({theta:t,y:t*e,v:t*(t*e)/e}));
    close("mean landing",sum(outcomes.map(x=>x.y))/2,0);
    close("mean worth at fixed child",sum(outcomes.map(x=>x.theta*.3/e))/2,0);
    close("tied worth",sum(outcomes.map(x=>x.v))/2,1);
}
// Known three-state chain. p moves one place toward recovery each turn,
// the recorded command stays at 0. The count stops at the first exit.
for(const h of [1,2,3,5,18,43]) for(let n=1;n<=h;n++){
    const c=3;
    const C=(s,k)=>Math.min(k,2-s);
    const V=(s,k)=>-c*C(s,k);
    const f=(s,j)=>+(s+j<2);
    const stay=(s,k)=>-c+V(s,k-1);
    const G=sum(arr(n,i=>V(0,h-i)-stay(0,h-i)));
    close("gap sum",G,c*Math.min(plus(h-2),n));
    const U=(s,k)=>k-C(s,k);
    close("upright turns",G/c,U(0,h)-U(0,h-n));
    const pay=-c*Math.min(n,2),end=Math.min(n,2);
    close("progress and one endpoint",G,pay+n*c+V(end,h-n)-V(0,h-n));
    const byAge=sum(arr(h-1,j=>Math.min(n,h-1-j)*(f(0,j)-f(1,j))));
    close("occupancy sums",byAge,G/c);
    const pert=(s,k)=>k>0?V(s,k)+Math.sin(k+s):0;
    const lhs=sum(arr(n,i=>{
        const k=h-i,q=Math.sin(i);
        return (pert(0,k)-q)-(-c+pert(0,k-1)-q);
    }));
    close("miss telescoping",lhs,pert(0,h)-pert(0,h-n)+c*n);
    const span=Math.abs(V(0,h-n)-V(2,h-n));
    le("one span",G,span+c*plus(n-2));
}
// First-exit conversion. Test equality at the endpoints of the sharp chord.
for(const h of [2,5,12,1000]) for(let d=1;d<h;d++) for(const q of [0,.03,.6,1]){
    const U=q*(h-1)+(1-q)*(h-1-d);
    close("first-exit bound",plus(U-(h-1-d))/d,q);
    const below=q*(h-1)+(1-q)*plus(h-2-d);
    le("later recovery",plus(below-(h-1-d))/d,q);
}
// Re-entry. For all supplied patterns of length <= 9, no run of k
// implies floor(d/k) or more down turns. An explicit pattern attains it.
for(let d=1;d<=9;d++) for(let k=1;k<=d;k++){
    const period=arr(d,i=>+((i+1)%k!==0));
    close("run count attained",sum(period),d-Math.floor(d/k));
    for(let pattern=0;pattern<2**d;pattern++){
        const x=arr(d,i=>(pattern>>i)&1);
        if(!x.join("").includes("1".repeat(k))) le("run count upper",sum(x),d-Math.floor(d/k));
    }
}
// Check the probability-contrast inequality in the two-dimensional
// orthogonal basis of an explicitly centered feature law.
for(const b of [[0,0],[.2,.23],[-.3,.16],[.5,0]])for(const n of [1,4,8,13]){
    const probs=[[-1,-1],[-1,1],[1,-1],[1,1]].map(x=>.5+dot(x,b));
    for(const f of probs){
        le("probability positive",0,f);
        le("probability bounded",f,1);
    }
    const D=[Math.sin(n),Math.cos(n*.11)];
    le("feature bound",Math.abs(dot(b,D)),.5*Math.sqrt(dot(D,D)));
}
const up=959*4.84/5.99;
console.log({count,maxError:Math.max(...Object.values(errors)),up,byEnd:up/999,by500:(up-499)/500});

// Exact finite sums for the examples in AstraDownSpell.md. No body rollout.
const sum=a=>a.reduce((x,y)=>x+y,0);
const arr=(n,f)=>Array.from({length:n},(_,i)=>f(i));
const sq=x=>x*x;
const zeros=n=>arr(n,()=>0);
const ones=n=>arr(n,()=>1);
const dot=(x,y)=>sum(x.map((v,i)=>v*y[i]));
const err={};
let count=0;
function le(k,x,y) {
    count++;
    const e=(x-y)/Math.max(1,Math.abs(x),Math.abs(y));
    if(!Number.isFinite(e)||e>1e-10) throw new Error(k+" "+e);
    err[k]=Math.max(0,err[k]??0,e);
}
const eq=(k,x,y)=>le(k,Math.abs(x-y)/Math.max(1,Math.abs(x),Math.abs(y)),0);
const c=4;
for(const n of [1,3,100,900]) for(const p of [.1,1,100]) {
    const solve=(z,x,y)=>dot(z,y)/(p+dot(z,x));
    const f=ones(n),y=f.map(()=>-c),exit=[...zeros(n-1),1],k=arr(n,i=>n-i);
    for(const eps of [0,1/900,.5,1]) {
        const x=arr(n,()=>eps);
        eq("diff",solve(x,x,y),-c*n*eps/(p+n*eps*eps));
        eq("td",solve(f,x,y),-c*n/(p+n*eps));
    }
    eq("completed diff",solve(exit,exit,y),-c/(p+1));
    eq("completed td",solve(f,exit,y),-c*n/(p+1));
    eq("completed pay",solve(f,f,k.map(a=>-c*a)),-c*n*(n+1)/(2*(n+p)));
    eq("aged diff",solve(f,f,y),-c*n/(p+n));
    eq("aged td",solve(k,f,y),-c*sum(k)/(p+sum(k)));
}
// Direct two-dimensional coefficient solve versus the centered Gram formula.
const inverse=([[a,b],[c,d]])=>[[d,-b],[-c,a]].map(row=>row.map(x=>x/(a*d-b*c)));
const mv=(A,x)=>A.map(row=>dot(row,x));
const update=(A,X)=>A.map((row,i)=>row.map((a,j)=>a+sum(X.map(x=>x[i]*x[j]))));
for(const X of [[[0,0]],[[1,2],[-1,-2]],[[1,0],[1,0]],[[.1,1],[-.2,.9],[.2,.8]],[[.001,0]]]) {
    const A=[[.8,.2],[.2,1.2]], n=X.length;
    const mean=arr(2,i=>sum(X.map(x=>x[i]))/n), centered=X.map(x=>x.map((a,j)=>a-mean[j]));
    const S=update(A,centered),d=dot(mean,mv(inverse(S),mean));
    const w=mv(inverse(update(A,X)),mean).map(x=>-c*n*x);
    for(const f of [[1,.3],[1,-.3],[0,.6]]) eq("spill",dot(f,w),-c*n*dot(f,mv(inverse(S),mean))/(1+n*d));
    eq("fraction",-dot(mean,w)/c,n*d/(1+n*d));
}
// Sum exact probabilities for two independent pairs of antithetic commands.
const d=(n,q)=>q===0?n:-Math.expm1(n*Math.log1p(-q))/q;
const q=1/900, varq=q*(1-2*q)/4;
let M=0,L=0,R=0,U=0;
for(let k=2;k<=900;k++) {
    const weight=(1-q)**(900-k+1);
    let square=0,mean=0,cross=0;
    for(const u of [0,.5]) for(const v of [0,.5]) {
        const probability=(u?2*q:1-2*q)*(v?2*q:1-2*q);
        const x1=d(k-1,q)-(1-u)*d(k-2,q);
        const x2=d(k-1,q)-(1-v)*d(k-2,q);
        const x=(x1+x2)/2;
        eq("pair identity",sq(x)-x1*x2,sq(x1-x2)/4);
        square+=probability*sq(x);
        mean+=probability*x;
        cross+=probability*x1*x2;
    }
    eq("direction",mean,1);
    eq("sample curvature",square,1+varq*sq(d(k-2,q)));
    eq("independent curvature",cross,1);
    M+=weight*square;
    L+=weight*mean;
    R+=weight*d(k-1,q);
    U+=weight*d(k-1,q)*mean;
}
eq("projected solution",R/U,1);
eq("surviving fraction",L/M,.021418163404782413);
const cost=(l,u,n)=>c*sum(arr(n,j=>(u**(j+1)-l**(j+1))/(j+1)))/(u-l);
const readings=[.9,.99,.999,.9999].map(l=>cost(l,1,900));
const H=n=>sum(arr(n,j=>1/(j+1)));
for(const [i,l] of [.9,.99,.999,.9999].entries()) {
    le("one failure",1-899*(1-l)/4,readings[i]/(c*900));
    eq("reported price",Math.round(readings[i]),[203,1110,2929,3521][i]);
}
for(const n of [1,10,100]) {
    const bySurvival=c*sum(arr(900,j=>(1+n)/(1+n+j)));
    eq("unobserved ranks",bySurvival,c*(n+1)*(H(n+900)-H(n)));
}
for(const h of [1,3,25,900]) for(const x of [0,1e-6,1/900,.1,.9,1]) {
    const cap=x===0?1:Math.min(1,1/(h*x));
    le("lower survival",(1-1/Math.E)*cap,d(h,x)/h);
    le("upper survival",d(h,x)/h,cap);
}
console.log({count,err,readings,diffFraction:L/M,tdFraction:R/U});

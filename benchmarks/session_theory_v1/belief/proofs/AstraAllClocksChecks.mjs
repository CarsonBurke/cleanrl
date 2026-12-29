// Finite arithmetic for AstraAllClocks.md. Known equations and laws only.
// No sampling, learned-body steps, action choices or parameter searches.
let count=0;
const errors={};
function close(key,a,b) {
    count++;
    const e=Math.abs(a-b)/Math.max(1,Math.abs(a),Math.abs(b));
    if(!(e<5e-10)) throw new Error(key+" "+a+" "+b);
    errors[key]=Math.max(errors[key]??0,e);
}
const arr=(n,f)=>Array.from({length:n},(_,i)=>f(i));
const mat=(m,n,f)=>arr(m,i=>arr(n,j=>f(i,j)));
const I=n=>mat(n,n,(i,j)=>+(i===j));
const ones=n=>arr(n,()=>1);
const sum=x=>x.reduce((a,b)=>a+b,0);
const dot=(x,y)=>sum(x.map((v,i)=>v*y[i]));
const scale=(t,x)=>x.map(v=>t*v);
const add=(x,y)=>x.map((v,i)=>v+y[i]);
const subtract=(x,y)=>add(x,scale(-1,y));
const mv=(A,x)=>A.map(row=>dot(row,x));
const tp=A=>A[0].map((_,i)=>A.map(r=>r[i]));
const mul=(A,B)=>A.map(r=>mv(tp(B),r));
const plus=(A,B)=>A.map((r,i)=>add(r,B[i]));
const minus=(A,B)=>A.map((r,i)=>subtract(r,B[i]));
const times=(a,A)=>A.map(r=>scale(a,r));
const gram=(X,B)=>mul(mul(X,B),tp(X));
const diag=(s,n)=>times(s,I(n));
const mean=x=>sum(x)/x.length;
const eqv=(key,x,y)=>x.forEach((v,i)=>close(key,v,y[i]));
const eqm=(key,A,B)=>A.forEach((r,i)=>eqv(key,r,B[i]));
function inv(A) {
    const n=A.length, a=A.map((r,i)=>r.concat(I(n)[i]));
    for(let k=0;k<n;k++) {
        if(!(a[k][k]>1e-14)) throw new Error("singular check matrix");
        a[k]=scale(1/a[k][k],a[k]);
        for(let i=0;i<n;i++) if(i!==k) a[i]=subtract(a[i],scale(a[i][k],a[k]));
    }
    return a.map(r=>r.slice(n));
}


const le=(key,a,b)=>close(key,Math.max(a,b),b);
const T=(h,x)=>x===1?h:(x===0?+(h>0):-Math.expm1(h*Math.log(x))/(1-x));
const rows=(q,c,h)=>h===0?[0,0,0]:[-c*(1+T(h-1,1-q)),-c,0];
// A stationary body. First row forces a stay, second an exit, third is up.
// The supplied stationary rule puts mass q on exit.
for(const q of [0,.001,.05,.5,1]){
    const c=4, Y=[[1-q,q,0],[0,0,1],[0,0,1]], r=[-c,-c,0];
    for(const h of [1,2,3,4,100,1000]){
        const Q=rows(q,c,h), value=-c*T(h,1-q);
        eqv("clock identity",subtract(Q,mv(Y,rows(q,c,h-1))),r);
        close("state read",dot(Y[0],Q),value);
        close("stay disadvantage",Q[0]-value,-c*q*T(h-1,1-q));
        const b=[1,2,3],g=[4,1,-1];
        if(h>=2){
            const raw=subtract(subtract(add(b,scale(h-1,g)),mv(Y,add(b,scale(h-2,g)))),r);
            const three=add(add(subtract(b,r),subtract(g,mv(Y,b))),scale(h-2,subtract(g,mv(Y,g))));
            eqv("three clocks",raw,three);
        }
        for(const d of [1,17,301]){
            const a=1-q, v=[0,1,2].map(i=>c*T(h+i*d,a));
            const second=2*v[1]-v[0]-v[2];
            close("second difference",second,c*a**h*(1-a**d)*T(d,a));
            const line=[v[0],(v[0]+v[2])/2,v[2]].map(x=>x+second/4);
            close("attained clock error",Math.max(...subtract(v,line).map(Math.abs)),second/4);
        }
    }
}
// One recorded command per clock. The second act has never been issued.
// The dynamics on the first act are known, so both bodies below agree there.
for(const h of [1,2,4,7]) for(const q of [0,.05,.5]){
    const c=4, w=.3;
    const L=mat(h,2*h,(i,j)=>+(j===2*i)-(1-q)*+(j===2*i-2)-q*+(j===2*i-1));
    const b0=arr(2*h,i=>Math.cos(i*.7));
    const mean=arr(h,i=>add(scale(w,[-c*(i+1),-c*(i+1)]),scale(1-w,rows(q,c,i+1).slice(0,2)))).flat();
    const l=arr(2*h,i=>+(i===2*h-2));
    const obs=scale(-c,ones(h));
    eqv("posterior means survive every row",mv(L,mean),obs);
    const alpha=mv(inv(mul(L,tp(L))),mv(L,l)), n=subtract(l,mv(tp(L),alpha));
    eqv("null component",mv(L,n),scale(0,ones(h)));
    const fromRows=dot(alpha,obs)+dot(n,b0);
    if(q===0||h===1) close("query in row space",dot(n,n),0);
    else if(!(dot(n,n)>1e-6))throw new Error("Unseen act falsely identified");
    const e=arr(2*h,i=>.15*Math.cos(i*2)), b=subtract(mean,e);
    close("signed error",dot(l,mean)-fromRows,dot(n,subtract(b,b0))+dot(l,e)-dot(alpha,mv(L,e)));
    le("mass bound",Math.abs(dot(l,e)-dot(alpha,mv(L,e))),.15*sum(n.map(Math.abs)));
}
for(const h of [3,4,12,117,612,1000]) for(const u of [.001,.05,.4,1]) for(const w of [.01,.4,.5,.96]){
    const lambda=1-(1-w)*u, variance=w*(1-w)*u*u;
    const trueLoss=w*h+(1-w)*T(h,1-u), plug=T(h,lambda);
    le("lower variance",variance,trueLoss-plug);
    le("upper variance",trueLoss-plug,h*(h-1)*(h-2)*variance/6);
    le("first-order sensitivity",Math.abs(h-plug),h*(h-1)*(1-lambda)/2);
    const b=h-1, covariance=w*(1-w)*u*(b-T(b,1-u));
    close("product correction",trueLoss,1+lambda*(w*b+(1-w)*T(b,1-u))+covariance);
}
close("shared coefficient cost",.5*(1000+T(1000,.95)),510);
close("mean only",T(1000,.975),40);
close("common path",.9999**612,.9406322154123843);

// Path products on supplied histories. Conditioning on the actual
// history permits different continuation laws from one age to the next.
for(const n of [2,3,11,50]){
    const C=arr(n+1,i=>i===n?0:1+.2*(n-1-i));
    const surv=arr(n,i=>i===n-1?0:(C[i]-1)/C[i+1]);
    const obs=arr(n,i=>i===n-1?0:.1+.7*surv[i]);
    let logW=0,logM=0,logSum=0,logSurvive=0;
    for(let i=0;i<n;i++){
        const s=surv[i],b=obs[i];
        const factor=b===0?0:s/b*(1+C[i+1])/C[i];
        const exit=(1-s)/(1-b)/C[i];
        close("martingale expectation",b*factor+(1-b)*exit,1);
        close("conditional hazard",(1-b)*0+(b?b*(1/b):0),b===0?0:1);
        if(i>0) logSum+=Math.log1p(1/C[i]);
        if(i<n-1){
            logW+=Math.log(s/b);
            logM+=Math.log(factor);
            logSurvive-=Math.log(b);
            close("survival hazard",logSurvive,-Math.log(obs.slice(0,i+1).reduce((a,z)=>a*z,1)));
        }else{
            logW+=Math.log((1-s)/(1-b));
            logM+=Math.log(exit);
        }
        close("path factorization",logM-logW,Math.log((1+C[i+1])/C[0])+logSum);
        if(i>0) le("duration Jensen",i*Math.log1p(1/mean(C.slice(1,i+1))),logSum);
    }
}
function cap(n,M){
    const m=Math.floor(M);
    if(n<=m)return 1;
    return (M-1)/m*(1-1/M)**(n-m-1);
}
function attained(n,M){
    const m=Math.floor(M);
    if(n<=m)return 1;
    const x=Math.min(M,n), survive=Math.min(1,(x-1)/Math.min(M,n-1));
    close("prescribed duration",x,1+survive*Math.min(M,n-1));
    return survive*attained(n-1,M);
}
for(const M of [1,1.2,2,2.9,3,4.5,33.04,40,200.25]) for(const n of [1,2,3,4,7,11,50,612,960]){
    const bound=cap(n,M), product=attained(n,M);
    if(bound===0)close("zero cap",product,0);
    else close("sharp cap",product/bound,1);
    if(Number.isInteger(M)&&M>1&&n>M) close("integer cap",bound/(1-1/M)**(n-M),1);
}
const prices=[[612,4.54],[960,5.99]].map(([n,c])=>{
    const M=150/c, first=1/Math.expm1(Math.log(1000/.05)/(n-1));
    const p=cap(n,M), weak=M*(1+1/M)**(-(n-1));
    le("sharpened probability",Math.log(p),Math.log(weak));
    close("relative sharpness",attained(n,M)/p,1);
    return {n,c,first,price:c*first,p};
});
close("first probability",prices[0].p/1.8716177978203477e-8,1);
close("second probability",prices[1].p/2.8348189215982516e-17,1);
// Normal probabilities by analytic Taylor series over |x| <= 4.
function Phi(x){
    let term=x, total=x;
    for(let k=1;k<100;k++){
        term*=-(x*x)/(2*k);
        total+=term/(2*k+1);
    }
    return .5+total/Math.sqrt(2*Math.PI);
}
close("normal cdf",Phi(1),.84134474606854);
close("normal tail",Phi(-2),.02275013194818);
for(const x of [-2,-1,-.5,0,1,2]){
    const shifts=[0,.1,.8,1,1.4];
    const hazards=shifts.map(d=>-Math.log(Phi(d-x)));
    le("mean shift", -Math.log(Phi(mean(shifts)-x)),mean(hazards));
    for(const u of shifts) le("opposite half-line",Phi(x-u),Phi(x+u));
}
const q=1-.05**(1/612);
close("hazard upper",q,.0048830264485402175);
close("monotone price",T(900,1-q),202.29049991547);
console.log({count,maxError:Math.max(...Object.values(errors)),prices});

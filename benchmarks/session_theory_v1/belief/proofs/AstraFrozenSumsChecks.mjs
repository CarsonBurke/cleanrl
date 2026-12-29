// Closed-form matrix checks for AstraFrozenSums.md. No draws, fit, or decisions.
// The last inputs in one table are fixed functions of preceding observations.
let count=0;
const errors={};
function close(key,a,b) {
    count++;
    const e=Math.abs(a-b)/Math.max(1,Math.abs(a),Math.abs(b));
    if(!(e<2e-9)) throw new Error(key+" "+a+" "+b);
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
const outer=(a,b)=>a.map(x=>b.map(y=>x*y));
const form=(x,A)=>dot(x,mv(A,x));
const trace=A=>sum(A.map((r,i)=>r[i]));
function ld(A) {
    const n=A.length, B=A.map(r=>r.slice());
    let s=0;
    for(let j=0;j<n;j++){
        const p=B[j][j];
        if(!(p>1e-14)) throw new Error("not positive definite");
        s+=Math.log(p);
        for(let i=j+1;i<n;i++) {
            const c=B[i][j]/p;
            B[i]=subtract(B[i],scale(c,B[j]));
        }
    }
    return s;
}
function logRowProducts(K,y) {
    let total=0;
    for(let i=0;i<y.length;i++) {
        const C=K.slice(0,i).map(r=>r.slice(0,i)), h=K[i].slice(0,i);
        const beta=mv(inv(C),h), v=K[i][i]-dot(beta,h);
        const e=y[i]-dot(beta,y.slice(0,i));
        total-=.5*(Math.log(v)+e*e/v);
    }
    close("successive conditional scores",total,-.5*(ld(K)+form(y,inv(K))));
    return total;
}
function gamma(K,s,u) {
    const R=diag(s,K.length), S=plus(R,K);
    const exact=ld(plus(S,times(u,K)))-ld(S);
    const d=trace(mul(K,inv(S)));
    le("trace bound",exact,u*d);
    const n=K.length, tr=trace(K), q=form(ones(n),K)/n;
    const phi=x=>Math.log1p(u*x/(x+s));
    const upper=phi(q)+(n===1?0:(n-1)*phi((tr-q)/(n-1)));
    le("two scalar bound",exact,upper);
    le("diagonal bound",upper,n*phi(tr/n));
    return {exact,d};
}
const indicator=(n,ix)=>arr(n,i=>+ix.includes(i));
const proj=a=>times(1/dot(a,a),outer(a,a));
const restriction=(K,ix)=>ix.map(i=>ix.map(j=>K[i][j]));
const examples=[];

// Each sign pattern specifies one deterministic argument for the identities.
// Prefixes on two paths with a common past must yield the same next input.
for(let mask=0;mask<32;mask++) {
    const n=5, y=arr(n,i=>((mask>>i)&1?1:-1)*(1+.125*i));
    const X=arr(n,i=>[1,.2*i,i===0?0:y[i-1],i===0?0:sum(y.slice(0,i))/i]);
    const kernel=gram(X,I(4));
    const parts=[[0],[1,2],[3,4]];
    const a=indicator(n,parts[2]), b=indicator(n,parts[1]);
    const cases=[diag(0,n),outer(ones(n),ones(n)),kernel,plus(kernel,diag(.03,n))];
    for(const K of cases) for(const s of [.1,1]) {
        const S=plus(K,diag(s,n));
        const log0=logRowProducts(S,y);
        for(const u of [.1,.5,2]) {
            const g=gamma(K,s,u);
            const blocks=parts.map(ix=>gamma(restriction(K,ix),s,u));
            le("block gamma",g.exact,sum(blocks.map(q=>q.exact)));
            le("block read",g.d,sum(blocks.map(q=>q.d)));
            const A=plus(S,times(u,K));
            for(const v of [.2,1,6]) for(const J of [1,2]) {
                const B=J===1?proj(a):plus(proj(a),proj(b));
                const C=plus(A,times(v*s,B));
                const logR=logRowProducts(C,y)-log0;
                const detPrice=g.exact+J*Math.log1p(v);
                le("noise subspace",ld(C)-ld(S),detPrice);
                if(J===1) {
                    const exact=g.exact+Math.log1p(v*s*form(a,inv(A))/dot(a,a));
                    close("rank one determinant",ld(C)-ld(S),exact);
                }
                const bounds=t=>{
                    const V=form(t,S), ell=form(t,K)/V;
                    const T=dot(t,y)**2/V, charge=1+ell/u+(1-ell)/v;
                    le("lower log likelihood ratio",.5*(T/charge-detPrice),logR);
                    return {T,charge};
                };
                const ba=bounds(a);
                if(J===2) {
                    const bb=bounds(b);
                    bounds(subtract(a,scale(3,b)));
                    le("mean of two",.5*((ba.T+bb.T)/(ba.charge+bb.charge)-detPrice),logR);
                }
            }
        }
    }
}

// Exact integration through degree four checks the drift and variance.
// The three nodes have the first four moments of a standard Gaussian.
for(const a of [0,1,-.5]) for(const S of [0,-2,4]) for(const m of [-1,.2,3])
for(const v of [.125,1,3.5]) for(const dV of [-1.2,0,2]) {
    const B=2*S*a*m+a*a*(m*m+v)-dV;
    const inc=z=>(S+a*(m+Math.sqrt(v)*z))**2-S*S-dV;
    const avg=f=>(4*f(0)+f(Math.sqrt(3))+f(-Math.sqrt(3)))/6;
    close("one-row drift",avg(inc),B);
    close("one-row variance",avg(z=>(inc(z)-B)**2),4*a*a*(S+a*m)**2*v+2*a**4*v*v);
}
for(const d of [1,10,500]) for(const s of [0,.1,1]) {
    const expected=((d+s)/(1+s)+s)/(1+s);
    close("forced next place",expected,1+(d-1)/(1+s)**2);
    if(d===500) examples.push({d,noiseVariance:s,expected});
}

// Heteroscedastic predictable noise and weights, checked at every prefix.
// The last group's conditional calculation also checks costs before a fixed cut.
for(let mask=0;mask<16;mask++) {
    const all=arr(5,i=>(i&&((mask>>(i-1))&1)?-.75:1.5)*(1+i/6));
    for(let n=1;n<=5;n++) {
        const y=all.slice(0,n), past=arr(n,i=>i?y[i-1]:0);
        const X=arr(n,i=>[1,past[i],sum(y.slice(0,i))*.2]);
        const K=gram(X,I(3));
        const N=mat(n,n,(i,j)=>i===j?.1+(past[i]+.3)**2:0);
        const a=arr(n,i=>.2+past[i]), h=mv(N,a), s=dot(a,h);
        const S=plus(K,N), V=form(a,S), R=dot(a,y);
        const baseline=logRowProducts(S,y);
        for(const u of [.05,.5,3]) for(const c of [.1,1,5]) {
            const A=plus(S,times(u,K));
            const C=plus(A,times(1/c,outer(h,h)));
            const logR=logRowProducts(C,y)-baseline;
            const Gamma=ld(A)-ld(S);
            const D=mat(n,n,(i,j)=>i===j?1/Math.sqrt(N[i][i]):0);
            close("whitened determinant",Gamma,gamma(gram(D,K),1,u).exact);
            le("adaptive rank one",ld(C)-ld(A),Math.log1p(s/c));
            le("adaptive e-value",.5*(R*R/(V+form(a,K)/u+c)-Gamma-Math.log1p(s/c)),logR);
        }
        if(n<3) continue;
        const split=2, B=[0,1], E=arr(n-split,i=>i+split);
        const b=y.slice(0,split), t=y.slice(split);
        const G=E.map(i=>B.map(j=>K[i][j])), W=mul(G,inv(restriction(S,B)));
        const d=mv(W,b), U=minus(restriction(S,E),mul(W,tp(G)));
        const e=subtract(t,d);
        close("conditional split",baseline,logRowProducts(restriction(S,B),b)+logRowProducts(U,e));
        le("conditional triangle",Math.abs(sum(t)),Math.abs(sum(d))+Math.abs(sum(e)));
    }
}

// The covariance of fixed latent training aggregates, computed two ways.
for(const s of [.001,.1,2]) for(const r of [1,2]) {
    const data=[[1,.2,0],[1,-1,1],[1,0,1],[1,.3,.2]];
    const query=[[1,1,2],[1,-1,.8],[1,.1,.3]];
    const G=gram(data,I(3)), k=mul(query,tp(data));
    const C=plus(G,diag(s,4)), W=inv(C);
    const P=mat(4,r,(i,j)=>j===0?1:i-1.5);
    const C0=gram(tp(P),minus(G,gram(G,W)));
    const H=mul(minus(k,mul(mul(k,W),G)),P);
    const C0a=times(s,gram(tp(P),minus(I(4),times(s,W))));
    const Ha=times(s,mul(k,mul(W,P)));
    eqm("latent anchors",C0,C0a);
    eqm("anchor cross block",H,Ha);
    const K=minus(gram(query,I(3)),gram(k,W)), a=ones(3);
    const q=form(a,K), m=form(mv(tp(H),a),inv(C0));
    le("projected variance",m,q);
    le("residual fraction",(q-m)/(q+3*s),1);
}

// In a triangular factorization some pivots can be zero. Later rows may
// depend on previous arguments. Check the two separate Cauchy steps.
for(let bits=0;bits<32;bits++) {
    const n=5, z=arr(n,i=>(bits>>i&1?1:-1)*(1+i/4));
    const eps=arr(n,i=>i%2===0?.3:-.4), U=[.6,-1.2], a=[0,0,1,1,1];
    const X=mat(n,2,(i,j)=>j===0?1:sum(z.slice(0,i)));
    const L=mat(n,n,(i,j)=>j===2||j>i?0:i===j?1:z[i-1]*.5);
    const y=add(mv(X,U),add(mv(L,z),eps));
    const noiseShare=dot(a,eps)**2/dot(a,a);
    const q=form(a,gram(L,I(n)));
    const V=q+form(a,gram(X,I(2)))+dot(a,a);
    const zeta=q/V;
    const limit=Math.sqrt((1-zeta)*(dot(U,U)+noiseShare))+Math.sqrt(zeta*dot(z,z));
    le("split projection",Math.abs(dot(a,y))/Math.sqrt(V),limit);
}
console.log({count,maxError:Math.max(...Object.values(errors)),examples});

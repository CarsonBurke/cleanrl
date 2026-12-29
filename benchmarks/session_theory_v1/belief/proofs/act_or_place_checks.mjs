// Finite identities for AstraActOrPlace.md. All designs, commands and laws
// below are supplied. No learned-body evaluations or program selection.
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

for(const n of [1,2,4,9,24]) for(const variance of [.15,1,9]) {
    const one=ones(n),U=mat(n,n,()=>1);
    const H=minus(I(n),times(1/n,U));
    const D=mat(n,n,(i,j)=>+(i===j)-+(i+1===j));
    const S=mat(n,n,(i,j)=>+(j>=i));
    eqm("difference inverse",mul(S,D),I(n));
    const Z=mat(n,3,(i,j)=>Math.sin((i+1)*.3+j)+.01*j*i);
    const W=[[.6,.1,-.2],[.1,.9,.1],[-.2,.1,.7]];
    const K=gram(Z,W),R=diag(variance,n),C=plus(K,R);
    const tau2=2.3;
    const HZ=mul(H,Z), Zbar=mv(tp(Z),scale(1/n,one));
    const Cc=inv(plus(inv(W),times(1/variance,mul(tp(HZ),HZ))));
    const nu=variance/n+dot(Zbar,mv(Cc,Zbar));
    const info=dot(one,mv(inv(C),one));
    close("mean variance",nu,1/info);
    for(const y of [scale(-4,one),arr(n,i=>i/4+Math.cos(i))]){
        const Mc=scale(1/variance,mv(Cc,mv(tp(HZ),mv(H,y))));
        const innovation=mean(y)-dot(Zbar,Mc);
        const b=tau2*innovation/(tau2+nu);
        const w=add(Mc,scale(innovation/(tau2+nu),mv(Cc,Zbar)));
        const alpha=mv(inv(plus(times(tau2,U),C)),y);
        close("rate conditional",b,tau2*sum(alpha));
        eqv("slope conditional",w,mv(W,mv(tp(Z),alpha)));
        eqv("conditional row",y,add(scale(b,one),add(mv(Z,w),mv(R,alpha))));
        if(y[0]===-4) {
            close("constant share",b,-4*tau2*info/(1+tau2*info));
            eqv("constant act",mv(Z,w),scale(-4/(1+tau2*info),mv(K,mv(inv(C),one))));
        }
        const P=plus(gram(S,diag(.6,n)),times(.3,U));
        const M=plus(gram(D,P),C);
        const V=mv(P,mv(tp(D),mv(inv(M),y)));
        const Vreturn=mv(P,mv(inv(plus(P,gram(S,C))),mv(S,y)));
        eqv("return and row",V,Vreturn);
        eqv("fitted row",y,add(mv(D,V),mv(C,mv(inv(M),y))));
    }
    // Conditional total-pay variance at a steady observation. Use n−1
    // independent differences so the centering projection needs no inverse.
    const F=mat(n,n,(i,j)=>i===j?1:Math.cos((i+1)*(j+1))/n);
    const fixed=plus(gram(F,I(n)),diag(.5,n));
    for(const P of [fixed,gram(S,diag(tau2,n)),gram(S,times(tau2,U))]) {
        const B=plus(diag(variance,n),times(.49,U)),s02=variance+.49*n;
        const M=plus(gram(D,P),B),Wv=mul(P,tp(D));
        const V=mv(Wv,mv(inv(M),scale(-4,one)));
        const post=minus(P,gram(Wv,inv(M)));
        eqv("posterior cross",V,scale(-4/s02,post[0]));
        const E=D.slice(0,-1);
        const left=n===1?P:minus(P,gram(mul(Wv,tp(E)),inv(gram(E,M))));
        close("share by total",V[0]/(-4*n),left[0][0]/(left[0][0]+n*s02));
    }
}

// Direct finite tridiagonal solves at several independent-level prior scales.
for(const L of [.1,.5,1,2,10,35,500]) for(const n of [1,2,10,30,100,300,600,900,1000]) {
    const lambda=1/(L*(1+L)),r=L/(L+1);
    const b=arr(n,i=>lambda+(i?2:1)),v=arr(n,()=>0);
    v[0]=-4;
    for(let i=1;i<n;i++) {
        b[i]-=1/b[i-1];v[i]+=v[i-1]/b[i-1];
    }
    v[n-1]/=b[n-1];
    for(let i=n-2;i>=0;i--) v[i]=(v[i]+v[i+1])/b[i];
    for(let i=0;i<n;i++) close("geometric profile",v[i],-4*L*(r**i-r**(2*n-i))/(1+r**(2*n+1)));
    const d=arr(n,i=>v[i]-(v[i+1]??0)),a=arr(n,i=>i%2?1:-1);
    const w=arr(n,i=>(-4-d[i])*a[i]);
    close("sign reversal",sum(arr(n,i=>d[i]-w[i]*a[i])),4*n+2*v[0]);
}
// Exact influence of a component of the actual response vector.
for(const n of [4,9,25]) for(const shared of [false,true]) {
    const Z=mat(n,3,(i,j)=>Math.sin(i*.2+j)+.04*i);
    const L=mat(n,3,(i,j)=>Math.cos(i*.7+j)-.08*j);
    const place=shared?L:L.map(v=>v.concat([0,0,0]));
    const act=shared?Z:Z.map(v=>[0,0,0].concat(v));
    const X=plus(place,act),d=X[0].length;
    const N=plus(diag(.5,d),mul(tp(X),X)),C=inv(N);
    const y=arr(n,i=>(i%2?1:-3)+i/7);
    const fit=r=>mv(C,mv(tp(X),r));
    const beta=fit(y);
    for(const j of [ones(n),arr(n,i=>+(i>=1&&i<=3)),arr(n,i=>+(i===1))]){
        const t=sum(j),p=dot(j,y)/t;
        const u=mv(tp(place),j),w=mv(tp(act),j);
        const f=mv(C,add(u,w)),rest=fit(subtract(y,scale(p,j)));
        eqv("contribution",beta,add(rest,scale(p,f)));
        close("place part",dot(j,mv(place,beta)),dot(u,rest)+p*dot(u,f));
        close("act part",dot(j,mv(act,beta)),dot(w,rest)+p*dot(w,f));
        const share=(dot(u,f)+dot(w,f))/t;
        close("combined share",share,dot(j,mv(X,f))/t);
        if(share>1||share<0) throw new Error("share bounds");
    }
}

// Conditioning on the past suffices for the centered noise calculation.
for(const n of [1,3,6]) {
    let drift=0,m2=0,predicted=0;
    for(let j=0;j<2**n;j++){
        let coin=0,correction=0,probability=1,variance=0,previous=0;
        for(let i=0;i<n;i++){
            const mu=.25+.35*previous,p=.55-.15*previous,a=(j>>i)&1;
            const include=+(i===0||previous===1),g=(1+i/3)*(1+previous);
            coin+=include*g*(a-p);
            correction+=include*g*(mu-p);
            variance+=include*g*g*mu*(1-mu);
            probability*=a?mu:1-mu;
            previous=a;
        }
        drift+=probability*(coin-correction);
        m2+=probability*(coin-correction)**2;
        predicted+=probability*variance;
    }
    close("predictable centering",drift,0);
    close("martingale variance",m2,predicted);
}
// The marginal evidence is identical for every allocation of the shared
// variance when the sum is recorded alone. Independent centered departures
// give a second sufficient reading.
for(const n of [2,4,11])for(const pi of [.1,.25,.8])for(const s2 of [.2,1.8]) {
    const a2=1.7,tau=pi*a2,omega=(1-pi)*a2,one=ones(n);
    const base=plus(times(a2,mat(n,n,()=>1)),diag(s2,n));
    const M=plus(plus(times(tau,mat(n,n,()=>1)),times(omega,mat(n,n,()=>1))),diag(s2,n));
    eqm("same covariance",base,M);
    close("same scores different split",tau*dot(one,mv(inv(M),scale(-4,one))),-4*tau/(a2+s2/n));
    const t=arr(n,i=>.3*(i-(n-1)/2)),W=dot(t,t);
    const X=tp([one,add(one,t)]),Z=[[1,1],[0,1]];
    const law=[[tau,0],[0,omega]],y=arr(n,i=>Math.sin(i)+i/5);
    const from=(X,Y,R)=>mv(law,mv(tp(X),mv(inv(plus(gram(X,law),R)),Y)));
    eqv("two projections",from(X,y,diag(s2,n)),from(Z,[mean(y),dot(t,y)/W],[[s2/n,0],[0,s2/W]]));
    const sign=[-1,0,1],mass=[1/6,2/3,1/6];
    const B=[[.7,-1.1],[-1.1,-.3]];
    let second=0;
    for(let i=0;i<3;i++)for(let j=0;j<3;j++){
        const x=[sign[i]*Math.sqrt(3),sign[j]*Math.sqrt(3)];
        const score=(dot(x,mv(B,x))-B[0][0]-B[1][1])/2;
        second+=mass[i]*mass[j]*score*score;
    }
    const BB=mul(B,B);
    close("score information",second,(BB[0][0]+BB[1][1])/2);
}
console.log({count,errors});

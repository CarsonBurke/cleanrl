// Finite arithmetic for AstraMissedLevel.md. Run with node. There are no
// random draws, body simulations or result-dependent choices of actions.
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
const D=n=>mat(n,n,(i,j)=>+(i===j)-+(i+1===j));
const qform=(v,M)=>dot(v,mv(M,v));
function ld(M) {
    // Symmetric positive matrices only.
    const A=M.map(v=>v.slice());
    let result=0;
    for(let i=0;i<A.length;i++){
        if(!(A[i][i]>0)) throw new Error("Expected a positive pivot");
        result+=Math.log(A[i][i]);
        for(let j=i+1;j<A.length;j++){
            const t=A[j][i]/A[i][i];
            for(let k=i+1;k<A.length;k++) A[j][k]-=t*A[i][k];
        }
    }
    return result;
}
const logp=(M,y)=>-0.5*(y.length*Math.log(qform(y,inv(M))/y.length)+ld(M));
const unit=M=>times(Math.exp(-ld(M)/M.length),M);
const effective=(n,k)=>{
    const L=(Math.sqrt(1+4*k)-1)/2, r=L/(1+L);
    return n-L*(1-r**(2*n))/(1+r**(2*n+1));
};
const clocks=[2,3,6,11];
const levels=[0,.01,.75,10,1000];
for(const n of clocks){
    const d=D(n), B=gram(d,I(n)), h=arr(n,i=>n-i), j=ones(n), last=arr(n,i=>+(i===n-1));
    eqv("level leaves endpoint",mv(d,j),last);
    eqv("rate survives",mv(d,h),j);
    close("tridiagonal determinant",ld(B),0);
    const eig=arr(n,i=>2-2*Math.cos((2*i+1)*Math.PI/(2*n+1)));
    const weights=eig.map(v=>(4/v-1)/(2*n+1));
    for(let i=0;i<n;i++){
        const a=(2*i+1)*Math.PI/(2*n+1), u=arr(n,j=>2*Math.sin((j+1)*a)/Math.sqrt(2*n+1));
        eqv("eigenvectors",mv(B,u),scale(eig[i],u));
        close("squared constant projection",dot(u,j)**2,weights[i]);
    }
    for(const k of levels){
        const W=inv(plus(I(n),times(k,B)));
        close("constant information",qform(j,W),effective(n,k));
        const derivative=eig.map(v=>v/(1+k*v)), mass=weights.map((v,i)=>v/(1+k*eig[i]));
        le("whole constant score",dot(derivative,mass)/sum(mass),mean(derivative));
        const t=.35, u=2.2, shape=gram(j.map(x=>[x]),I(1));
        const M=plus(plus(I(n),times(k,B)),times(t+u,shape));
        close("collinear",t*qform(j,inv(M)),t/(t+u+1/effective(n,k)));
        for(let i=0;i<n;i++) for(let end=i+2;end<=n;end++){
            const spell=arr(n,j=>+(i<=j&&j<end));
            le("isolated spell",logp(plus(I(n),times(k,B)),spell),logp(I(n),spell));
        }
    }
    for(const rho of [.03,.9,.99]){
        const K=mat(n,n,(i,j)=>rho**Math.abs(i-j));
        const M=gram(d,K);
        close("persistent level",M[0][0],2*(1-rho));
        if(n>2) close("persistent lag",M[0][1],-((1-rho)**2));
    }
    const F=mat(n,2,(i,j)=>j===0?h[i]:Math.sin(.43*i));
    const Z=mat(n,2,(i,j)=>j===0?Math.cos(1.24*i):Math.sin(2.12*i));
    const V=mul(d,F), X=V.map((v,i)=>v.concat(Z[i]));
    const lambda=[.2,2,1.5,.4], L=mat(4,4,(i,j)=>i===j?lambda[i]:0);
    const KV=gram(V,[[5,0],[0,.5]]), KA=gram(Z,[[1/1.5,0],[0,2.5]]);
    const C=plus(plus(I(n),KV),KA), Cinv=inv(C), g=Math.exp(-ld(C)/n);
    for(const k of levels){
        const M=plus(C,times(k,B)), U=inv(M), W=inv(plus(I(n),times(k,B)));
        const dual=mul(inv(plus(L,mul(tp(X),mul(W,X)))),mul(tp(X),W));
        eqm("row versus coefficient",dual,mul(inv(L),mul(tp(X),U)));
        for(const s of [j,j.map((x,i)=>+(i<n*.7)),last]){
            const f=mv(dual,s), m=dot(s,s);
            const share=K=>dot(s,mv(K,mv(U,s)))/m;
            close("four shares",sum([KV,KA,times(k,B),I(n)].map(share)),1);
            for(const [K,start] of [[KV,0],[KA,2]]){
                const width=qform(s,K)/m**2;
                const move=f.slice(start,start+2).reduce((v,x,j)=>v+lambda[start+j]*x*x,0);
                le("head width",share(K)**2,width*move);
                le("head movement",move,qform(s,W)/4);
                const other=K===KV?KA:KV;
                const P=inv(plus(plus(I(n),times(k,B)),other));
                le("sharpened bound",share(K)**2,width*qform(s,P)/4);
            }
        }
        for(const y of [j,last,h,arr(n,i=>Math.cos(2*i))]){
            const e=mv(Cinv,y), R=qform(e,B)/dot(e,y);
            const gain=logp(M,y)-logp(C,y);
            le("global ceiling",gain,n/2*Math.log((1+k*R)/(1+k*g)));
            le("all k ceiling",gain,n/2*Math.max(0,Math.log(R/g)));
            close("profile invariant",logp(M,y),logp(times(13,M),y));
            close("shape normalized",logp(M,y),logp(unit(M),y));
        }
    }
}
{
    const B=gram(D(3),I(3)), y=arr(3,i=>Math.sin(3*Math.PI*(i+1)/7));
    const lambda=2-2*Math.cos(3*Math.PI/7);
    close("three-turn second eigenvalue",qform(y,B)/dot(y,y),lambda);
    le("positive adjacent product",0,y[0]*y[1]+y[1]*y[2]);
    le("down first",lambda,5/3);
    close("up later",logp(B,y)-logp(I(3),y),1.5*Math.log(lambda));
}
// Equation (6). In dimension two a direct angle integral gives the exact
// probability under diagonal shapes, excluding the all-ties case.
for(const t of [1.01,2,10,100,10000]){
    const M=[[1/t,0],[0,t]], M0=diag(7,2);
    const score=Math.exp(-ld(times(.5,plus(unit(M),unit(M0))))/2);
    const shape=2/Math.sqrt((1+t)*(1+1/t));
    close("pair determinant",score,shape);
    le("pair angle integral",2/Math.PI*Math.atan(t**(-.5)),shape);
}
// The two supplied tapes from section 4. Block tridiagonal solves keep
// the 1,000-turn cases linear in H. No inverses at that scale.
function difference(n,k){
    const piv=arr(n,i=>1+(i===n-1?1:2)*k);
    for(let i=1;i<n;i++) piv[i]-=k*k/piv[i-1];
    function solve(y){
        const z=y.slice();
        for(let i=1;i<n;i++) z[i]+=k*z[i-1]/piv[i-1];
        z[n-1]/=piv[n-1];
        for(let i=n-2;i>=0;i--) z[i]=(z[i]+k*z[i+1])/piv[i];
        return z;
    }
    return {solve, logdet:sum(piv.map(Math.log))};
}
for(const n of clocks) for(const k of levels){
    const {solve,logdet}=difference(n,k), M=plus(I(n),times(k,gram(D(n),I(n))));
    eqv("tridiagonal solution",solve(ones(n)),mv(inv(M),ones(n)));
    close("pivot determinant",logdet,ld(M));
}
function episode(k,two){
    const H=1000, N=two?2*H:H;
    const {solve,logdet}=difference(H,k);
    const constant=ones(H), g=arr(H,i=>i%2?11:-9);
    close("large spell",dot(constant,solve(constant)),effective(H,k));
    const tapes=two?[g.map(x=>x-2),g.map(x=>-x)]:[scale(-1,constant)];
    let v=0,u=0,y=0,proj=0;
    for(const tape of tapes){
        close("common pay total",sum(tape),-H);
        let suffix=0;
        for(let i=H-1;i>=0;i--){
            suffix+=tape[i]+1;
            le("suffix price miss",Math.abs(suffix),10);
        }
        v+=dot(g,solve(g));
        u+=dot(g,solve(tape));
        y+=dot(tape,solve(tape));
        proj+=dot(g,solve(constant));
    }
    const r2=u*u/(v*y), l=Math.max(1,(N-1)*r2/(1-r2));
    const profile=-.5*(N*Math.log(y*(1-r2+r2/l)/N)+tapes.length*logdet+Math.log(l));
    const share=(proj/v)*(1-1/l), fixed=proj/(1+v);
    return {share,profile,fixed};
}
const one=[episode(0,false),episode(1000,false)], two=[episode(0,true),episode(1000,true)];
close("profile one, k=0",one[0].share,.008909899999);
close("profile one, k=1000",one[1].share,.96939513027);
close("profile two, k=0",two[0].share,0);
close("profile two, k=1000",two[1].share,.9693946605);
close("log gain one",one[1].profile-one[0].profile,-1631.13816446);
close("log gain two",two[1].profile-two[0].profile,653.40856221);
console.log({count,maxError:Math.max(...Object.values(errors)),one,two});

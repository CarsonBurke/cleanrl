// Exact arithmetic checks for AstraWrittenRows.md. Finite sums under stated
// laws, matrix identities and normal moments. No experiments or policy search.
const sq=x=>x*x;
const errors=new Map();
let count=0;
function check(key,z,tol=1e-10) {
    count++;
    if(!Number.isFinite(z)||z>tol) throw new Error(key+" "+z);
    errors.set(key,Math.max(errors.get(key)??0,z,0));
}
const close=(key,x,y)=>check(key,Math.abs(x-y)/Math.max(1,Math.abs(x),Math.abs(y)));
const plus=(a,b)=>a.map((x,i)=>x+b[i]);
const minus=(a,b)=>a.map((x,i)=>x-b[i]);
const scale=(x,a)=>a.map(y=>x*y);
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
const mul=(M,x)=>M.map(r=>dot(r,x));
const quad=(A,x)=>dot(x,mul(A,x));
const diff=(A,B)=>A.map((row,i)=>minus(row,B[i]));
const outer=x=>x.map(a=>scale(a,x));
const rank=(A,x)=>A.map((r,i)=>plus(r,scale(x[i],x)));
const inv=A=>{
    const [[a,b],[c,d]]=A;
    return [[d,-b],[-c,a]].map(row=>scale(1/(a*d-b*c),row));
};
const trprod=(A,B)=>A.reduce((s,r,i)=>s+dot(r,B[i]),0);

// Independent of the size of the initial discrepancy, verify the conditional
// energy with imperfect instruments and correlated landing/pay innovations.
for(const r of [-.6,0,.4]) for(const z of [[0,0],[.3,.1],[1,-.3],[-1,2]]) {
    const A=[[2,r],[r,.8]], C=inv(A), l=quad(C,z), k=scale(1/(1+l),mul(C,z)), next=rank(A,z);
    const reduction=diff(C,inv(next));
    const phi=[1,.8], mean=[.25,.6], x0=minus(phi,mean), sig=[.2,-.7];
    const B=outer(sig);
    close("inverse update",trprod(B,reduction),(1+l)*quad(B,k));
    for(const beta of [[.3,1],[-1,-.4],[1.2,-.8]]) {
        const truth=[1.2,-.8], a=minus(truth,beta), U=dot(x0,a), W=quad(A,a);
        const facts=[-1,1].map(sign=>{
            const psi=plus(mean,scale(sign,sig)), x=minus(phi,psi), pay=dot(x0,truth)+sign*.9;
            const delta=pay-dot(x,beta), updated=plus(beta,scale(delta,k));
            const change=quad(next,minus(truth,updated))-W;
            const post=pay+dot(psi,updated)-dot(phi,beta);
            close("pathwise energy",change,sq(delta-dot(z,a))-sq(delta)/(1+l));
            close("postwrite",post,delta*(1+dot(psi,k)));
            return {delta,change,post,psi};
        });
        const avg=f=>facts.reduce((s,y)=>s+f(y)/2,0);
        const s2=avg(y=>sq(y.delta-U));
        close("predictable miss",avg(y=>y.delta),U);
        close("conditional energy",avg(y=>y.change),(-U*U+l*s2)/(1+l)+sq(dot(minus(x0,z),a)));
        const gamma=avg(y=>dot(minus(y.psi,mean),k)*(y.delta-U));
        close("postwrite mean",avg(y=>y.post),U*(1+dot(mean,k))+gamma);
        check("cross term",(1+l)*sq(gamma)-s2*trprod(B,reduction));
    }
}

// Four possible symbols per row. Before each symbol the old and new command
// laws are fixed. The second bit is a fresh landing read. All 64 strings of
// three rows are summed exactly. Q^p=phi*theta is known analytically.
const theta=1.4;
const old=s=>.25+.05*s;
const phi=(t,s,a)=>1+.3*s+.6*a+.2*t;
const mean=(t,s)=>t===3?0:phi(t,s,old(s));
const bern=(prob,bit)=>bit?prob:1-prob;
const sum=f=>f(0)+f(1);
const choice=(s,eta)=>(1-eta)*old(s)+eta*(.8-.1*s);
function numbers(t,s,a,b,eta,mistake,A,beta,test) {
    const f=phi(t,s,a), p=old(s), q=choice(s,eta), prob=.3+.2*a;
    const psi=mean(t+1,b), x=f-psi;
    const forecast=sum(j=>bern(prob,j)*mean(t+1,j)), x0=f-forecast;
    const cash=x0*theta+.7*(b-prob);
    const z=test==="real"?x:x0+mistake*(.5-a);
    const l=z*z/A, k=z/(A+z*z), delta=cash-x*beta;
    const U=x0*(theta-beta), s2=prob*(1-prob)*sq(.7+(mean(t+1,1)-mean(t+1,0))*beta);
    const c=1+psi*k, cbar=1+forecast*k;
    const e=c*delta, adv=(f-mean(t,s))*beta, td=e+adv;
    const actual=(q-p)*.6*theta, promise=(q-p)*.6*beta;
    return {p,q,prob,psi,x,x0,cash,z,l,k,delta,U,s2,c,cbar,e,adv,td,actual,promise};
}
for(const eta of [0,.2,.7,1]) for(const test of ["real","instrument"]) for(const mistake of [0,.4]) {
    const hist=[0,1,2].map(()=>({tv:0,charge:0,old:0,under:0,over:0,mismatch:0}));
    let gain=0,promise=0,trueSum=0,residual=0,tdClaim=0,tdCost=0,rawF=0,factor=0;
    let energy=0,weighted=0,variation=0,weight2=0,conditional=0,change=0;
    for(let i=0;i<64;i++) {
        let pp=1,pq=1,A=.65,beta=-.1,s=0,cash=0,adv=0,e=0,f=0;
        const rows=[];
        let regular=.65,raw=.65*beta,r2=.65*beta*beta;
        let priced=0,paid=0,init=.65*sq(theta-beta),meanCost=0,direction=0,covCost=0,use=0;
        let spent=0,known=0,signal=0,truth=0,shifts=0;
        for(let t=0;t<3;t++) {
            const a=(i>>(2*t))&1, b=(i>>(2*t+1))&1;
            const law=(v,y)=>numbers(t,s,v,y,eta,mistake,A,beta,test);
            const j=law(a,b), w=pq/pp;
            const E=(policy,fn)=>sum(v=>bern(policy,v)*sum(y=>bern(.3+.2*v,y)*fn(law(v,y))));
            const m=E(j.p,o=>o.td), n=E(j.q,o=>o.td);
            pp*=bern(j.p,a)*bern(j.prob,b);
            pq*=bern(j.q,a)*bern(j.prob,b);
            const bias=(pq-pp)/(pq+pp);
            // Bookkeeping of prefix functions uses the full sequence masses
            // after the inner loop, once for each complete observed string.
            const record={t,w,m,n,j,local:bern(j.p,a)/bern(j.q,a)};
            rows.push(record);
            const update=j.k*j.delta;
            cash+=j.cash;
            adv+=j.adv;
            e+=j.e;
            f+=sq(j.delta)/(1+j.l);
            regular+=sq(j.x);
            raw+=j.x*j.cash;
            r2+=sq(j.cash);
            priced+=j.promise;
            paid+=j.actual;
            signal+=.6*(j.q-j.p);
            shifts+=signal*update;
            truth+=j.actual-j.promise;
            spent+=sq(bias*j.c)*(1+j.l);
            meanCost+=sq(j.U)/(1+j.l);
            known+=(j.s2*j.l)/(1+j.l)+sq((j.x0-j.z)*(theta-beta));
            direction+=sq(bias*j.cbar)*(1+j.l);
            use+=sq(bias)/(1+j.l);
            const gamma=sum(y=>bern(j.prob,y)*(law(a,y).psi-phi(t,s,a)+j.x0)*j.k*(law(a,y).delta-j.U));
            covCost+=(1+j.l)*sq(gamma);
            beta+=update;
            A+=sq(j.z);
            s=b;
        }
        close("telescope",cash,mean(0,0)*(-.1)+adv+e);
        close("retrospective price",truth,shifts+signal*(theta-beta));
        if(test==="real") close("batch and path",f,r2-raw*raw/regular);
        gain+=(pq-pp)*cash;
        trueSum+=pq*paid;
        promise+=pq*priced;
        residual+=(pq-pp)*e;
        rawF+=(pp+pq)*f;
        factor+=(pp+pq)*spent;
        conditional+=(pp+pq)*meanCost;
        energy+=(pp+pq)*(init+known);
        change+=(pp+pq)*A*sq(theta-beta);
        variation+=(pp+pq)*covCost;
        weighted+=(pp+pq)*direction;
        weight2+=(pp+pq)*use;
        for(const {t,w,m,n,j,local} of rows){
            const h=hist[t], miss=1-Math.min(1,w);
            h.tv+=pp*(2-4*w/(1+w));
            h.charge+=(pp+pq*local)*sq(j.e);
            h.old+=pp*j.actual;
            h.under-=pp*miss*j.actual;
            h.over+=pp*miss*(.6*theta-j.actual);
            tdClaim+=pq*(n-m);
            tdCost+=(pq-pp)*m;
        }
    }
    close("true advantages",gain,trueSum);
    close("written price",gain,promise+residual);
    close("changed visits",gain,tdClaim+tdCost);
    const by=key=>hist.reduce((s,h)=>s+h[key],0);
    check("overlap lower",by("old")+by("under")-gain);
    check("overlap upper",gain-by("old")-by("over"));
    check("triangular",Math.abs(tdCost)-hist.reduce((s,h)=>s+Math.sqrt(Math.max(0,h.tv)*h.charge),0),1e-8);
    if(test==="real") check("raw inequality",sq(gain-promise)-rawF*factor);
    else {
        close("summed conditional energy",conditional,energy-change);
        check("combined",Math.abs(gain-promise)-Math.sqrt(energy*weighted)-Math.sqrt(variation*weight2));
    }
}

// Equations (10) and (11) with two non-orthogonal feature directions.
for(const r of [-.4,0,.6]) {
    let A=[[1,r],[r,1]],beta=[.3,.7];
    const truth=[.8,-.6], W=quad(A,minus(truth,beta));
    const requests=[[1,-2],[-.3,.6],[.7,-.4],[.1,-.2],[2,-1]];
    const xs=[[0,.2],[.7,.3],[.1,.7],[.3,-.1]];
    const target=t=>plus(truth,[.05*t*t,-.3*t]);
    let S=[0,0], F=0, actual=0, revised=0, moving=0, drift=0;
    for(const [t,x] of xs.entries()) {
        const C=inv(A), l=quad(C,x), k=scale(1/(1+l),mul(C,x));
        const v=requests[t], w=requests[t+1], error=minus(truth,beta), u=dot(x,error);
        const next=rank(A,x), D=inv(next);
        close("energy left",quad(A,error),W-F);
        check("contrast error",sq(dot(v,error))-quad(C,v)*(W-F));
        close("leverage",quad(D,w)-quad(C,v),quad(D,w)-quad(D,v)-sq(dot(v,mul(C,x)))/(1+l));
        S=plus(S,v);
        const write=scale(u,k);
        actual+=dot(v,error);
        revised+=dot(S,write);
        moving+=dot(v,minus(target(t),beta));
        if(t+1<xs.length) drift+=dot(S,minus(target(t+1),target(t)));
        F+=sq(u)/(1+l);
        A=next;
        beta=plus(beta,write);
    }
    close("final revision",actual,revised+dot(S,minus(truth,beta)));
    close("moving revision",moving,revised+dot(S,minus(target(xs.length-1),beta))-drift);
}

// Two exact one-pass counterexamples. Check the second asymptotic expansion
// from the product across just episode n, without iterating a training job.
for(const n of [1,2,10,100,1000,10000]) {
    const beta=n/(1+2*n);
    check("stuck",beta-.75);
    const exactNumerator=n, exactPrecision=1+2*n;
    close("two-turn update",(exactNumerator+1)/(exactPrecision+2),
        beta-beta/(exactPrecision+1)+(1-beta+beta/(exactPrecision+1))/(exactPrecision+2));
    const total=sq(1-beta)/(1+1/exactPrecision)+sq(1-beta+beta/(exactPrecision+1))/(1+1/(exactPrecision+1));
    check("asymptotic cost",Math.abs(total-.5)-2/n);
}
for(const H of [3,5,10,1000]) for(const n of [100,1000,10000]) {
    let A=1+(n-1)*H*(H+1)*(2*H+1)/6, decrement=0;
    for(let k=H;k>=1;k--) {
        A+=k*k;
        decrement-=Math.log1p(-k/A);
    }
    check("asymptotic exponent",Math.abs(n*decrement*(2*H+1)/3-1)-3/n);
}

// A revealed sign is used by one program and discarded by the other.
for(const cost of [.1,.4,1.3]) for(const uses of [0,1]) {
    const first=-cost+uses;
    const later=[-1,1].reduce((a,b)=>a+.5*b*(b-uses*b),0);
    close("news split",first+later,1-cost);
}

// Truncated standard normal moments for supplied first commands only.
const density=x=>Math.exp(-x*x/2)/Math.sqrt(2*Math.PI);
function tail(z) {
    if(z<0) return 1-tail(-z);
    if(z>2) {
        let f=0;
        for(let i=180;i>=1;i--) f=i/(z+f);
        return density(z)/(z+f);
    }
    let term=z, sum=0;
    for(let j=0;j<32;j++) {
        sum+=term/(2*j+1);
        term*=-.5*z*z/(j+1);
    }
    return .5-density(0)*sum;
}
const choose=(n,j)=>j===0||j===n?1:choose(n-1,j)+choose(n-1,j-1);
function inside(m,s,l,u,k) {
    const a=(l-m)/s,b=(u-m)/s;
    const I=[tail(a)-tail(b),density(a)-density(b)];
    for(let i=2;i<=k;i++) I.push(a**(i-1)*density(a)-b**(i-1)*density(b)+(i-1)*I[i-2]);
    let term=0;
    for(let i=0;i<=k;i++) term+=choose(k,i)*m**(k-i)*s**i*I[i];
    return term;
}
const moment=(m,s,k)=>(-1)**k*tail((1+m)/s)+tail((1-m)/s)+inside(m,s,-1,1,k);
const first=m=>moment(m,.1,4)-.1*moment(m,.1,2);
const baseline=first(0);
for(const m of [.05,.1,.15,.19]) {
    check("small move loses",first(m)-baseline);
    check("clipping",first(m)-baseline-(m**4-.04*m*m));
    close("symmetry",first(m),first(-m));
}
check("jump",.448-(first(1)-baseline));
console.log({count,errors:Object.fromEntries(errors),small:first(.1)-baseline,jump:first(1)-baseline});

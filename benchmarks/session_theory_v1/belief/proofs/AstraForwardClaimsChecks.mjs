// Exact finite sums for AstraForwardClaims.md. No sampled trajectories,
// policy selection, generated training rows or learned dynamics.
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
const mean=(r,f)=>sum(r.map(f))/r.length;
const variance=(r,f)=>{const m=mean(r,f);return mean(r,x=>(f(x)-m)**2);};
const add=(x,y)=>x.map((a,i)=>a+y[i]);
const sub=(x,y)=>x.map((a,i)=>a-y[i]);
// Centered outcomes on [-a,b].
for(const a of [1,4,9])for(const b of [.12,2,6])for(const d of [.1,.6,1]){
    for(const v of [0,.01,.1,.5,1,3,7,24]){
        const c=Math.min(b,v/d), p=c/(d+c);
        close("sharp conditional mean",p*(-d)+(1-p)*c,0);
        le("sharp conditional variance",p*d*d+(1-p)*c*c,v);
        close("sharp one-try probability",p,Math.min(b/(b+d),v/(v+d*d)));
    }
    for(const l of [0,.13,.72,1]){
        const v=b*(l*d+(1-l)*a);
        const p=l*b/(b+d)+(1-l)*b/(b+a);
        close("fixed variance probability",p,1-(v+a*d)/((a+b)*(b+d)));
        for(const t of [-a,-d,-.2*d,0,.4*b,b]){
            le("quadratic majorant",+(t<=-d),1-(t+a)*(t+d)/((a+b)*(b+d)));
        }
    }
}
// Fully specified filtration with four fair command coins and four
// fair response coins. The response can leave the process deterministic
// given the commands. Values are given explicitly, never fitted.
const H=4, atoms=2**(2*H), zero=[0,0];
const sign=(n,k)=>(n>>k)&1?1:-1;
const V=(t,m)=>(H-t)*(.35+.17*m);
const loc=(t,m)=>t===H?0:1+.1*t*m*m;
function record(id,s,beta){
    let m=.1, issued=[], test=1, testPeak=1;
    for(let t=0;t<H;t++){
        const x=sign(id,2*t), z=sign(id,2*t+1);
        const f=[loc(t,m),(.8-.1*m)*x];
        const a=.2*m+.5*x, c=.4+.07*t+.1*m;
        const Q=V(t,m)+c*x, b=dot(f,beta), q=Q+b, v=V(t,m)+beta[0]*f[0];
        const sn=s*(1+m*m), eps=sn*z;
        const next=.5*m+.35*a+s*z;
        const chi=[loc(t+1,next),0];
        const future=V(t+1,next), r=Q+eps-future;
        const child=future+dot(chi,beta);
        const d=q-r-child, C=q-v;
        close("issued residual",d,dot(sub(f,chi),beta)-eps);
        const bound=10*(H-t);
        test*=(bound-r-future)/(bound-Q);
        testPeak=Math.max(test,testPeak);
        const tag=(.2*m+x+.3*t);
        const fixed=[.5,.84], df=sub(f,chi);
        const dd=dot(f,fixed)-r-dot(chi,fixed);
        close("fixed-base identity",dot(df,sub(fixed,beta)),r+dd-dot(df,beta));
        issued.push({m,x,z,Q,q,b,v,r,f,chi,d,C,tag,eps,c,child,V:V(t,m),sn,
            meanBias:beta[0]*f[0],errAmp:beta[1]*(.8-.1*m)});
        m=next;
    }
    let G=0;
    for(let i=H-1;i>=0;i--){G+=issued[i].r;issued[i].G=G;}
    return {id,issued,test,testPeak};
}
function suffix(atom,t){
    const rows=atom.issued.slice(t), first=rows[0];
    let L=0,forward=0,rawScore=0,cum=0,vRaw=0,vCorr=0,act=0,eps=0,sumC2=0;
    for(const [j,row] of rows.entries()){
        if(j){
            L+=row.C;
            rawScore+=2*row.C*(row.G-2*row.m)-row.C**2;
            forward+=row.C**2-2*L*row.d;
            sumC2+=row.C**2;
            vRaw+=row.c**2;
            vCorr+=row.errAmp**2;
            act+=row.b-row.meanBias;
        }
        cum+=row.d;
        eps+=row.eps;
        vRaw+=row.sn**2;
        vCorr+=row.sn**2;
    }
    const raw=first.q-first.G;
    close("corrected by coins",cum,raw+L);
    close("errors telescope",cum,first.b+act-eps);
    return {cum,raw,vRaw,vCorr,rawScore,forward,b:first.b,L,sumC2};
}
function trace(atom,end){
    let L=0,read=0,target=0,noise=0,charge=0;
    for(let i=0;i<end;i++){
        const row=atom.issued[i];
        noise+=L*(row.b-row.meanBias);
        charge+=L*L*row.errAmp**2;
        L+=row.tag;
        read+=L*row.d;
        noise-=L*row.eps;
        charge+=L*L*row.sn**2;
        target+=row.tag*row.b;
    }
    target-=L*(end===H?0:atom.issued[end].meanBias);
    close("prefix price",read-target,noise);
    return {noise,charge};
}

const examples=[];
for(const s of [0,.35])for(const beta of [[1.1,0],[.6,-.2],[.3,-1.8]]){
    const population=arr(atoms,i=>record(i,s,beta));
    close("one-step product",mean(population,r=>r.test),1);
    for(const a of [1.01,1.1,1.4,2,5])le("test crossing",mean(population,r=>+(r.testPeak>=a)),1/a);
    for(let t=0;t<H;t++){
        const stride=2**(2*t+1);
        for(let id=0;id<stride;id++){
            const group=arr(atoms/stride,k=>suffix(population[id+k*stride],t));
            const b=group[0].b;
            close("selected mean raw",mean(group,x=>x.raw),b);
            close("selected mean corrected",mean(group,x=>x.cum),b);
            const raw=variance(group,x=>x.raw), corr=variance(group,x=>x.cum);
            close("raw variance",raw,mean(group,x=>x.vRaw));
            close("corrected variance",corr,mean(group,x=>x.vCorr));
            close("raw score",raw-corr,mean(group,x=>x.rawScore));
            close("forward score",raw-corr,mean(group,x=>x.forward));
            if(t===0&&id===1)examples.push({s,beta,raw,corr});
            if(t<H-1){
                const e=mean(group,x=>x.sumC2);
                const a=(mean(group,x=>x.forward)+e)/(2*e);
                close("optimal coefficient",mean(group,x=>x.L*(x.raw+a*x.L)),0);
                le("optimal versus raw",variance(group,x=>x.raw+a*x.L),raw);
                le("optimal versus unscaled",variance(group,x=>x.raw+a*x.L),corr);
            }
        }
    }
    for(const stop of [()=>1,()=>2,()=>H,r=>r.issued[0].r>0?1:H,r=>r.issued[1].z>0?2:3]){
        const g=population.map(r=>trace(r,stop(r)));
        close("predictable prefix",mean(g,x=>x.noise),0);
        close("overlap price",mean(g,x=>x.noise**2),mean(g,x=>x.charge));
    }
    const errors=population.map(atom=>{
        let L=zero, full=zero, moment=zero;
        for(const x of atom.issued){
            L=add(L,x.f);
            full=add(full,sub(L.map(v=>v*x.d),x.f.map(v=>v*dot(x.f,beta))));
            moment=add(moment,x.f.map(v=>v*(x.d-dot(sub(x.f,x.chi),beta))));
        }
        return {full,moment};
    });
    for(const key of ["full","moment"])for(let i=0;i<2;i++){
        close("mean estimating equations",mean(errors,e=>e[key][i]),0);
    }
}
// A response can resolve two questions while moving the life forecast
// only in one known direction. Arbitrarily many actions can have zero
// forward innovation if the sign is already used correctly after the row.
for(const h of [1,2,20,1000])for(const theta of [-1,1]){
    close("old child",h*(theta/h),theta);
    close("live revision",theta+(h-1)*theta,h*theta);
    close("refitted residual",theta+(h-1)*theta-h*theta,0);
    close("memory action",theta*theta,1);
}
for(const a of [0,.25,1])for(const b of [0,-1,2]){
    const coins=[-1,1].flatMap(x=>[-1,1].map(y=>({eps:x,z:a*x+b*y})));
    const k=mean(coins,r=>r.eps*r.z)/mean(coins,r=>r.eps**2);
    close("unexplained write",mean(coins,r=>r.z**2),k*k+mean(coins,r=>(r.z-k*r.eps)**2));
}
// Section 7. Sum over the time of the first exit, including the censored atom.
{
    const H=1000,p=.04,q=1-p,L=(1-q**(H-1))/p;
    const spells=arr(H,i=>{
        const t=i+1,prob=t<H?p*q**i:q**i,n=Math.min(t,H-1);
        const D=t===1?0:t<H?t-1-L:n-L;
        const first=t===1?-1:-(1+L),child=t===H?-1:0;
        close("sum equals command telescope",D,first+n-child);
        if(n>=50)le("retained lower bound",.48,D/n);
        return {n,prob,D,d:D/n};
    });
    const read=cases=>{
        const mass=sum(cases.map(x=>x.prob));
        const E=f=>sum(cases.map(x=>x.prob*f(x)))/mass;
        const m=E(x=>x.d),v=E(x=>(x.d-m)**2);
        return [mass,E(x=>x.D),m,v];
    };
    const all=read(spells),retained=read(spells.filter(x=>x.n>=50));
    [1,0,-1.48711547694,8.30730166778].forEach((x,i)=>close("all spells",all[i],x));
    [q**49,48,.61954400427,.00887893725].forEach((x,i)=>close("retained spells",retained[i],x));
    close("skill from selection",retained[2]**2-retained[3],.37495583597);
    examples.retained=retained;
}
console.log({count,maxError:Math.max(...Object.values(errors)),examples});

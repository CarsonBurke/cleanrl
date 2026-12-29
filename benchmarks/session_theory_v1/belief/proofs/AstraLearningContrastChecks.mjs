// Deterministic algebra for AstraLearningContrast.md. Finite probability
// tables and explicitly given conditional means. No samples or policy search.
let count=0;
const errors={};
function close(key,a,b) {
    count++;
    const e=Math.abs(a-b)/Math.max(1,Math.abs(a),Math.abs(b));
    if(!(e<1e-10)) throw new Error(key+" "+a+" "+b);
    errors[key]=Math.max(errors[key]??0,e);
}
const le=(key,x,y)=>close(key,Math.max(x,y),y);
const arr=(n,f)=>Array.from({length:n},(_,i)=>f(i));
const mat=(m,n,f)=>arr(m,i=>arr(n,j=>f(i,j)));
const sum=x=>x.reduce((a,b)=>a+b,0);
const dot=(x,y)=>sum(x.map((v,i)=>v*y[i]));
const mv=(A,x)=>A.map(row=>dot(row,x));
const tp=A=>A[0].map((_,i)=>A.map(r=>r[i]));
const minus=(x,y)=>x.map((v,i)=>v-y[i]);
function solve(A,b) {
    const a=A.map((r,i)=>r.concat(b[i]));
    for(let i=0;i<a.length;i++) {
        const p=a[i][i];
        if(!(Math.abs(p)>1e-14)) throw new Error("singular check matrix");
        a[i]=a[i].map(x=>x/p);
        for(let k=0;k<a.length;k++) if(i!==k) {
            const c=a[k][i];
            a[k]=a[k].map((x,j)=>x-c*a[i][j]);
        }
    }
    return a.map(r=>r[a.length]);
}
const avg=(x,f)=>sum(x.map(f))/x.length;
const examples={};
// A specified four-turn probability table. Each private sign x and response
// sign z is fair. The values V and Q are given, independently of the checks.
const T=4, dim=3;
const sign=(id,j)=>((id>>j)&1)?1:-1;
const features=(t,m)=>t===T?[0,0,0]:[1,t,(1+m)**2];
const V=(t,m)=>(T-t)*(.7+.1*m);
const N=(t,m,k)=>t===T?0:dot(features(t,m),[2.3,-.3,-.8])+k*m;
function tape(id,s,k,gauge){
    const shift=(j,a)=>j===T?0:gauge*(a+.15*j);
    let m=.1,W=1,cum=0,tag=0;
    const rows=[];
    for(let t=0;t<T;t++){
        const x=sign(id,2*t),z=sign(id,2*t+1);
        const next=.69*m+.37*x+s*z, f=features(t,m),h=features(t+1,next);
        const n=N(t,m,k),nn=N(t+1,next,k),l=(.45-.05*m+.12*t)*x;
        const eps=s*(1+.2*m*m)*z, Q=V(t,m)+(.16+.14*m)*x, q=Q-n-l;
        const v=V(t,m)-n,r=Q+eps-V(t+1,next),e=r+V(t+1,next)-nn-q;
        const w=(.65-.05*t+.1*m)*x, c=(.12*m+.46)*x, ratio=1+.5*w;
        const eShift=r+V(t+1,next)-nn+shift(t+1,next)-q-shift(t,m);
        const nHat=(j,a)=>j===T?0:a+.04*j;
        close("row residual",e,n-nn+l+eps);
        const u=.12*m-.01*t, uNext=t===T-1?0:.12*next-.01*(t+1);
        rows.push({t,m,f,h,df:minus(f,h),x,z,eps,v,q,l,w,c,r,e,eShift,n,nn,
            L:n+l,W,ratio,cum,tag:tag+c,u,uNext,delta:n-nHat(t,m),
            dnHat:nHat(t,m)-nHat(t+1,next)});
        W*=ratio; cum+=w; tag+=c;m=next;
    }
    let Z=0,Zs=0;
    for(let i=T-1;i>=0;i--){
        Z+=rows[i].e;Zs+=rows[i].eShift;rows[i].suffix=Z;
        close("common level",Zs,Z-shift(i,rows[i].m));
    }
    const J=sum(rows.map(x=>x.r));
    close("ledger decomposition",Z,rows[0].n+sum(rows.map(x=>x.eps+x.l)));
    close("return and ledger",J,rows[0].v+Z+sum(rows.map(x=>x.q-x.v)));
    return {id,W,J,rows,Z};
}
for(const s of [0,.33])for(const k of [0,.7])for(const gauge of [0,9]){
    const tapes=arr(4**T,i=>tape(i,s,k,gauge));
    const E=f=>avg(tapes,f);
    const S=f=>E(t=>sum(t.rows.map(f)));
    const G=S(x=>x.w*x.L);
    close("commands fixed",G,S(x=>x.w*x.suffix));
    close("prefix identity",G,S(x=>(x.cum+x.w)*x.e));
    close("prefix unchanged under common levels",G,S(x=>(x.cum+x.w)*x.eShift));
    for(let i=0;i<T;i++){
        const groups=arr(2**(2*i+1),()=>[]);
        for(const a of tapes)groups[a.id%groups.length].push(a.rows[i]);
        for(const g of groups)close("suffix after each command",avg(g,x=>x.suffix),g[0].L);
    }
    const variance=E(t=>(t.Z-t.rows[0].n)**2),B=S(x=>x.l*x.l),I=S(x=>x.w*x.w);
    close("variance decomposition",variance,B+S(x=>x.eps**2));
    le("covered contrast bound",Math.abs(G),Math.sqrt(B*I));
    const A=mat(dim,dim,(i,j)=>S(x=>x.f[i]*x.df[j]));
    const d=arr(dim,i=>S(x=>x.w*x.h[i])),y=arr(dim,i=>S(x=>x.f[i]*x.e));
    const b=solve(A,y),a=solve(tp(A),d);
    for(let i=0;i<dim;i++)for(let j=0;j<dim;j++)
        close("symmetric part",A[i][j]+A[j][i],
            E(t=>t.rows[0].f[i]*t.rows[0].f[j])+S(x=>x.df[i]*x.df[j]));
    for(const t of tapes) {
        let R=-dot(a,t.rows[0].f),out=-t.rows[0].u;
        for(const x of t.rows) {
            x.R=R; x.out=out;
            x.ua=dot(a,x.f);R=x.w+dot(a,x.df);
            out=x.w+x.u-x.uNext;
        }
        t.tail=R;
    }
    const read=S(x=>(x.w+x.ua)*x.e);
    close("primal and dual",read,S(x=>x.w*x.e)+dot(d,b));
    close("bias equality",G-read,S(x=>x.R*x.n));
    for(let i=0;i<dim;i++)close("orthogonality",S(x=>x.R*x.f[i]),0);
    close("norm preservation",S(x=>x.R*x.R)+E(t=>t.tail**2),I);
    le("bias certificate",Math.abs(G-read),Math.sqrt(I*S(x=>(x.n-dot(x.f,b))**2)));
    if(k===0)close("represented future learning",G,read);
    close("prospective correction",G-S(x=>(x.w+x.u)*(x.e-x.dnHat)),S(x=>x.out*x.delta));
    close("prospective grade",S(x=>2*x.tag*x.e-x.c*x.c),B-S(x=>(x.l-x.c)**2));
    const alt=E(t=>(t.W-1)*t.J),miss=E(t=>(t.W-1)*t.Z),chi=E(t=>(t.W-1)**2);
    close("likelihood ratio",E(t=>t.W),1);
    close("whole course",alt,S(x=>x.W*x.ratio*(x.q-x.v))+miss);
    close("alternative remainder",miss,S(x=>x.W*(x.ratio-1)*x.l));
    close("path chi squared",chi,S(x=>x.W**2*(x.ratio-1)**2));
    le("chi squared bound",Math.abs(miss),Math.sqrt(B*chi));
    if(!gauge) examples[s+","+k]={G,read,B,variance,alt,miss};
}
// A three-valued write summary, both with and without sufficiency.
for(const k of [0,.6,-1.3]){
    const atoms=arr(8,i=>{
        const x=sign(i,0),z=sign(i,1),eps=sign(i,2);
        const s=x+z,b=s+.42*s*s,m=b+k*(x-z);
        return {x,z,s,b,m,Y:m+.18*eps,w:2*x};
    });
    const E=f=>avg(atoms,f);
    for(const r of atoms){
        const group=atoms.filter(x=>x.s===r.s);
        r.D=avg(group,x=>x.w);
        close("response given the summary",r.b,avg(group,x=>x.Y));
    }
    const delta=E(x=>x.w*x.Y),p=E(x=>x.D*x.b);
    close("summary split",delta,p+E(x=>(x.w-x.D)*(x.m-x.b)));
    le("summary remainder",Math.abs(delta-p),Math.sqrt(E(x=>(x.w-x.D)**2)*E(x=>(x.m-x.b)**2)));
    if(k===0){
        const mean=E(x=>x.b),b=atoms.map(x=>x.b);
        le("summary spread",Math.abs(delta),Math.sqrt(E(x=>x.D**2)*E(x=>(x.b-mean)**2)));
        le("summary variation",Math.abs(delta),(Math.max(...b)-Math.min(...b))*E(x=>Math.abs(x.D))/2);
    }
    const C=E(x=>x.s*x.s),d=E(x=>x.s*x.w),c=E(x=>x.s*x.Y),mean=E(x=>x.Y);
    le("two residuals",Math.abs(delta-d*c/C),Math.sqrt((E(x=>x.w**2)-d*d/C)*(E(x=>(x.Y-mean)**2)-c*c/C)));
}
for(const R of [0,1]){
    const atoms=arr(8,i=>{
        const A=i&1,s=[sign(i,1),sign(i,2)];
        return {A,L:s[A]*s[R]};
    });
    const L=arr(2,a=>avg(atoms.filter(x=>x.A===a),x=>x.L));
    close("common mean",avg(atoms,x=>x.L),.5);
    close("reversal",L[1]-.25-L[0],R?.75:-1.25);
}
for(const p of [.01,.25,.5,.99]){
    for(const N of [.08,.3,.65,.99]){
        const bound=Math.min(N/(1-p),(1-N)/p),a=N-(1-p)*bound,b=N+p*bound;
        close("mean gain",p*a+(1-p)*b,N);
        close("gap attained",b-a,bound);
        le("first support",0,a);
        le("second support",b,1);
    }
}
const fair=f=>(f(-1)+f(1))/2;
close("same row alternative d",fair(w=>(w-w)*w),0);
close("same row original d",fair(w=>(w+1/(2-w))*w),4/3);
for(const w of [.01,.12,.49,.5,.61,.95,.999,1]){
    const loss=Math.min(1,(1-w)/w);
    le("admissible mixture action",w*loss,1-w);
    le("variation comparison",loss,2*(1-w));
}
// Three-turn observable write and its one-contrast rank test.
{
    const c=1/8;
    const tables=[1/8,-1/8].map(gamma=>{
        const beta=1/4-gamma;
        const tapes=arr(8,id=>{
            let u=0,total=0;const obs=[],e=[],f=[],x=[],claims=[];
            for(let i=0;i<3;i++){
                const h=3-i,s=sign(id,i),o=beta+gamma*s, r=u-c*(s>0);
                const q=h*u-c*(s>0)-(h-1)*c/2, next=(h-1)*(u+o-c/2);
                const error=r+next-q;
                close("frozen discrepancy",error,(h-1)*o);
                obs.push(o);claims.push(q);e.push(error);f.push(h-1);x.push((h-1)*s);
                total+=r;u+=o;
            }
            const scale=dot(f,x)/dot(f,f),PX=x.map((a,i)=>a-f[i]*scale);
            const B=dot(PX,PX);
            if(sign(id,0)!==sign(id,1)){
                const lambda=PX.map(z=>4*z/B);
                close("contrast only",dot(lambda,e),4*gamma);
                close("leverage",dot(lambda,lambda),16/B);
            }else close("no rank",B,0);
            return {first:sign(id,0),obs,claims,total};
        });
        const G=avg(tapes.filter(x=>x.first>0),x=>x.total)-avg(tapes.filter(x=>x.first<0),x=>x.total);
        close("action ranking",G,4*gamma-c);
        return {G,tape:tapes[7]};
    });
    const a=tables[0].tape,b=tables[1].tape;
    close("same paid life",a.total,b.total);
    a.obs.forEach((o,i)=>close("same observations",o,b.obs[i]));
    a.claims.forEach((q,i)=>close("same forecasts",q,b.claims[i]));
    examples.sameTape=tables.map(x=>x.G);
}
console.log({count,maxError:Math.max(...Object.values(errors)),examples});

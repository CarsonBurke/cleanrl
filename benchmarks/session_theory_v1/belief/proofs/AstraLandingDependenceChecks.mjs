// Exact finite-law sums for AstraLandingDependence.md.
// No draws or agent actions. The atom probabilities and observations
// below are fully specified for small analytical examples.
let count=0;
const errors={};
function close(key,a,b) {
    count++;
    const e=Math.abs(a-b)/Math.max(1,Math.abs(a),Math.abs(b));
    if(!(e<5e-10)) throw new Error(key+" "+a+" "+b);
    errors[key]=Math.max(errors[key]??0,e);
}
const le=(key,a,b)=>close(key,Math.max(a,b),b);
const sum=x=>x.reduce((a,b)=>a+b,0);
const dot=(x,y)=>sum(x.map((v,i)=>v*y[i]));
const sub=(x,y)=>x.map((v,i)=>v-y[i]);
const tr=A=>A[0][0]+A[1][1];
const det=A=>A[0][0]*A[1][1]-A[0][1]*A[1][0];
const tp=A=>A[0].map((_,j)=>A.map(row=>row[j]));
const prod=(A,B)=>A.map(a=>tp(B).map(b=>dot(a,b)));
const inv=A=>[[A[1][1]/det(A),-A[0][1]/det(A)],[-A[1][0]/det(A),A[0][0]/det(A)]];
const covBound=(A,B)=>Math.sqrt(Math.max(0,tr(prod(A,B))+2*Math.sqrt(Math.max(0,det(A)*det(B)))));
const exp=(rows,f)=>sum(rows.map(row=>row.p*f(row)))/sum(rows.map(row=>row.p));
const mean=(rows,f)=>[0,1].map(j=>exp(rows,r=>f(r)[j]));
function cov(rows,f,g=f){
    const a=mean(rows,f),b=mean(rows,g);
    return [0,1].map(i=>[0,1].map(j=>exp(rows,r=>(f(r)[i]-a[i])*(g(r)[j]-b[j]))));
}
const z=r=>r.z;
let largestRatio=0;
for(const prob of [.12,.5,.78])for(const mode of [1,2,3])for(const w of [-1,0,.3,1]){
    const tape=[];
    for(const i of [-1,1])for(const j of [-1,1])for(const k of [-1,1]){
        tape.push({p:(i===1?prob:1-prob)*(j===1?.3:.7)/2,i,j,k,z:[i+w*j,k+.2*i+.7*j]});
    }
    const C0=cov(tape,z), P=inv(C0);
    let groups=[tape], lhs=0, normalized=0, spent=0, used=0;
    for(const time of [0,1,2,3]){
        const newer=[];
        for(const group of groups){
            const weight=sum(group.map(r=>r.p)), C=cov(group,z), m=mean(group,z);
            const key=r=>time===0?(mode===1?r.i:r.i*r.j):time===1?r.j:time===2?r.i:r.k;
            const bins=[-1,1].map(a=>group.filter(r=>key(r)===a)).filter(g=>g.length>0);
            newer.push(...bins);
            const post=r=>mean(bins.find(g=>g.includes(r)),z);
            const y=r=>time===0?key(r):key(r)+.2;
            const u=r=>[.5+w*y(r)+.2*y(r)**2,mode*y(r)-1];
            const B=cov(group,u), R=cov(group,post), c=mean(group,u);
            const gamma=exp(group,r=>dot(u(r),sub(z(r),m)));
            close("posterior revision",gamma,exp(group,r=>dot(sub(u(r),c),sub(post(r),m))));
            const v=tr(prod(C0,B)), s=tr(prod(P,R));
            le("trace root",Math.abs(gamma),covBound(B,R));
            le("prior charge",gamma**2,v*s);
            const reduction=tr(prod(P,C))-sum(bins.map(b=>sum(b.map(r=>r.p))/weight*tr(prod(P,cov(b,z)))));
            close("total variance",s,reduction);
            const ey=exp(group,y), cross=[0,1].map(i=>exp(group,r=>(y(r)-ey)*(r.z[i]-m[i])));
            const affine=dot([w+.4*ey,mode],cross);
            le("quadratic remainder",Math.abs(gamma-affine),.2*Math.sqrt(exp(group,r=>(y(r)-ey)**4)*tr(R)));
            if(v>1e-12)normalized+=weight*gamma**2/v;
            lhs+=weight*Math.abs(gamma);
            spent+=weight*s;
            used+=weight*v;
        }
        groups=newer;
    }
    close("two read directions",spent,2);
    le("sequential charge",normalized,spent);
    le("absolute price",lhs**2,spent*used);
    largestRatio=Math.max(largestRatio,normalized/spent);
}
for(const e of [.001,.1,2])for(const sign of [1,-1]){
    const rows=[-1,1].map(i=>({p:.5,z:[i*sign/e,0],u:[i*e,0]}));
    const U=cov(rows,r=>r.u), C=cov(rows,z);
    close("sharp dependence",tr(cov(rows,r=>r.u,z)),sign);
    close("fixed variances",covBound(U,C),1);
    for(const n of [1,2,4,1000]){
        const all=r=>[n*r.u[0],0];
        close("same counterfactual claim",tr(cov(rows,all,z)),n*sign);
        close("common field",covBound(cov(rows,all),C),n);
    }
}
// Equality with both matrices nonsingular. R=A U A, A positive definite,
// hence the symmetric square root in the trace is U^(1/2) A U^(1/2).
for(const t of [-.6,0,.5,1.2])for(const b of [-.7,0,.7]){
    const U=[[2,t],[t,1]], A=[[1,b],[b,3]], R=prod(prod(A,U),A);
    close("two-dimensional equality",covBound(U,R),tr(prod(A,U)));
}
// A row can reveal two signs while the read varies only with the first.
{
    const rows=[];
    for(const i of [-1,1])for(const j of [-1,1]){
        rows.push({p:.25,z:[i,j],u:[i,i],visible:[i,0]});
    }
    const U=cov(rows,r=>r.u), R=cov(rows,z), Ru=cov(rows,r=>r.visible);
    close("conditional reduction",tr(cov(rows,r=>r.u,z)),tr(cov(rows,r=>r.u,r=>r.visible)));
    close("visible bound",covBound(U,Ru),1);
    close("complete bound",covBound(U,R),Math.sqrt(2));
}
console.log({count,maxError:Math.max(...Object.values(errors)),largestRatio});

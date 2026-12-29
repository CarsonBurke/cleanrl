// Finite sums for AstraBayesRevisions.md. These test algebra, not a controller.
let count=0;
const errors={};
function check(key,value) {
    count++;
    if(!Number.isFinite(value)||value>1e-10) throw new Error(key+" "+value);
    errors[key]=Math.max(0,errors[key]??0,value);
}
const close=(key,x,y)=>check(key,Math.abs(x-y));
const sq=x=>x*x;
const pmf=[.1,.15,.32,.43];
const sum=xs=>xs.reduce((s,x)=>s+x,0);
const dot=(x,y)=>sum(x.map((a,i)=>a*y[i]));
const all=[0,1,2,3];
const Z=[[-1,1],[-1,-1],[2,1],[2,-1]];
const mul=(M,x)=>M.map(v=>dot(v,x));
const quad=(x,A)=>dot(x,mul(A,x));
const inv=([[a,b],[c,d]])=>[[d,-b],[-c,a]].map(r=>r.map(x=>x/(a*d-b*c)));
function belief(support) {
    const mass=sum(support.map(i=>pmf[i]));
    const mean=f=>sum(support.map(i=>pmf[i]*f(i)))/mass;
    const beta=[0,1].map(j=>mean(i=>Z[i][j]));
    const C=beta.map((x,j)=>beta.map((y,k)=>mean(i=>(Z[i][j]-x)*(Z[i][k]-y))));
    return {mass,mean,beta,C};
}
const initial=belief(all), inv0=inv(initial.C);
const trace=C=>sum(C.map((r,i)=>dot(r,inv0[i])));
close("initial rank",trace(initial.C),2);

// Three supplied partitions. Orders of revelation can depend on observations.
// A cell with identical responses on the next row has no remaining innovation.
for(const first of [[0,0,1,1],[0,1,0,1],[0,1,1,1],[0,0,0,0]]) {
    const trials=[];
    for(const i of all) {
        let support=all, abs=0, normalized=0, likely=1, maxSpent=0;
        for(let t=0;t<3;t++) {
            const prior=belief(support);
            const label=j=>t===0?first[j]:t===1?(first[j]?j%2:Math.floor(j/2)):j;
            const phi=t===0?[.7,-.3]:t===1?[.1+prior.beta[1],.6]:[1,prior.beta[0]];
            const F=j=>1+dot(phi,Z[j]);
            const price=quad(phi,initial.C);
            const range=Math.max(...support.map(F))-Math.min(...support.map(F));
            const labels=[...new Set(support.map(label))];
            let expected=0,meanError=0;
            for(const key of labels) {
                const b=belief(support.filter(j=>label(j)===key)), w=b.mass/prior.mass;
                const innovation=b.mean(F)-prior.mean(F);
                expected+=w*(sq(innovation)/price+trace(b.C));
                meanError+=w*innovation;
            }
            close("centering",meanError,0);
            check("conditional trace",expected-trace(prior.C));
            support=support.filter(j=>label(j)===label(i));
            const posterior=belief(support), p=posterior.mass/prior.mass;
            const e=posterior.mean(F)-prior.mean(F);
            const diff=posterior.beta.map((x,j)=>x-prior.beta[j]);
            close("linear revision",dot(phi,diff),e);
            check("Cauchy",sq(e)/price-quad(diff,inv0));
            check("range price",Math.abs(e)-range*(1-p));
            normalized+=sq(e)/price;
            maxSpent=Math.max(maxSpent,normalized+trace(posterior.C));
            abs+=range?Math.abs(e)/range:0;
            likely*=p;
        }
        close("likelihood",likely,pmf[i]);
        check("product price",abs-3*(1-pmf[i]**(1/3)));
        check("log price",3*(1-pmf[i]**(1/3))+Math.log(pmf[i]));
        trials.push({normalized,maxSpent});
    }
    check("expected price",initial.mean(i=>trials[i].normalized)-2);
    for(const b of [2,2.5,3,5,10]) {
        check("crossing",b*initial.mean(i=>Number(trials[i].maxSpent>=b))-2);
    }
}

// True reference program uses an exactly revealed sign on the second turn.
// Compute the same old question after conditioning on the observed row.
for(const w of [.001,.1,.3,.5,.9]) {
    const signs=[-1,1], mean=f=>(1-w)*f(-1)+w*f(1);
    const center=mean(x=>x), variance=mean(x=>sq(x-center));
    close("unit rank",mean(x=>sq(x-center)/variance),1);
    close("prior versus selected",sq(1-center)/variance,(1-w)/w);
    for(const edge of [0,1,.3]){
        // A first row pays .2 times the sign. Later p acts on that sign.
        const F=x=>.2*x+edge;
        for(const x of signs) {
            const h2=edge*x*x;
            close("old question",.2*x+h2-mean(F),F(x)-mean(F));
        }
    }
    // Noisy sign, then pay theta times the sign seen. In this case the
    // extra term of (2) is needed even with perfect Bayesian conditioning.
    for(const reliability of [.51,.7,.95,1]){
        const p=(x,y)=>x===y?reliability:1-reliability;
        const G=(x,y)=>.2*y+x*y, F=x=>sum(signs.map(y=>p(x,y)*G(x,y)));
        let square=0,cross=0,total=0;
        for(const y of signs) {
            const py=mean(x=>p(x,y)), post=f=>mean(x=>f(x)*p(x,y))/py;
            const h=post(x=>x*y), e=.2*y+h-mean(F);
            const revision=post(F)-mean(F), within=post(x=>G(x,y)-F(x));
            close("stochastic decomposition",e,revision+within);
            square+=py*sq(within);
            total+=py*e;
            cross+=py*revision*within;
        }
        close("stochastic centering",total,0);
        check("within Jensen",square-mean(x=>sum(signs.map(y=>p(x,y)*sq(G(x,y)-F(x))))));
        if(reliability===1) close("deterministic limit",square,0);
        if(reliability===.7&&w===.3) check("terms need not be orthogonal",1e-4-Math.abs(cross));
    }
}
console.log({count,errors});

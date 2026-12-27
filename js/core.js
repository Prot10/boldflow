// Small shared kit: maths, colours, canvases that draw only while on screen, scroll progress.
export const $=(s,e=document)=>e.querySelector(s),$$=(s,e=document)=>[...e.querySelectorAll(s)];
export const TAU=Math.PI*2,cl=(v,a=0,b=1)=>v<a?a:v>b?b:v,mix=(a,b,t)=>a+(b-a)*t,sm=(v,a=0,b=1)=>{const t=cl((v-a)/(b-a));return t*t*(3-2*t)};
export const still=matchMedia('(prefers-reduced-motion: reduce)').matches;
export const rng=s=>()=>(s=(s*48271)%2147483647)/2147483647;
export const gauss=r=>()=>Math.sqrt(-2*Math.log(r()||1e-9))*Math.cos(TAU*r());
export const mean=v=>{let s=0;for(const a of v)s+=a;return s/v.length};
export const norm=v=>{const m=mean(v),s=Math.sqrt(mean(v.map(a=>(a-m)**2)));return v.map(a=>(a-m)/s)};
export const corr=(a,b)=>{const p=norm(a),q=norm(b);return mean(p.map((v,i)=>v*q[i]))};
// The colours of andreaprotani.com: EEG is its signal green, fMRI its warm; the ramp runs through the warm
export const C={bg:'#0b0d10',ink:'#f2f0eb',soft:'#8b919e',dim:'#565c68',eeg:'#3ee8a0',r1:'#e8956a',r2:'#f5d6bd',line:'rgba(255,255,255,.1)'};
const R=[[0,[30,16,11]],[.28,[108,54,33]],[.55,[232,149,106]],[.78,[245,205,176]],[1,[250,240,230]]];
export const hot=(t,a=1)=>{t=cl(t);let i=0;while(i<R.length-2&&t>R[i+1][0])i++;const[p,c]=R[i],[q,d]=R[i+1],k=(t-p)/(q-p);return`rgba(${c.map((v,j)=>Math.round(mix(v,d[j],k))).join()},${a})`};
export const rgba=(h,a)=>{const n=parseInt(h.slice(1),16);return`rgba(${n>>16},${n>>8&255},${n&255},${a})`};
export const FONT='Figtree,system-ui,sans-serif',DISPLAY='Newsreader,Georgia,serif',MONO="'IBM Plex Mono',ui-monospace,monospace";
export const text=(x,s,a,b,{c=C.soft,al=1,sz=15,w=500,an='left',f=FONT}={})=>{if(al<.01)return;x.save();x.globalAlpha*=al;x.fillStyle=c;x.font=`${w} ${sz}px ${f}`;x.textAlign=an;x.fillText(s,a,b);x.restore()};
// A canvas with its size in CSS pixels
export class View{constructor(cv,gl){this.cv=cv;this.gl=gl;if(!gl)this.x=cv.getContext('2d');this.W=0;this.H=0}
 fit(){const b=this.cv.getBoundingClientRect(),d=Math.min(devicePixelRatio||1,2),w=Math.round(b.width*d),h=Math.round(b.height*d);if(this.cv.width!==w||this.cv.height!==h){this.cv.width=w;this.cv.height=h}this.W=b.width;this.H=b.height;this.d=d;if(this.x){this.x.setTransform(d,0,0,d,0,0);this.x.clearRect(0,0,this.W,this.H)}return this.W>0&&this.H>0}}
// run(t,dt) every frame while `el` is on screen; with reduced motion only when something changes
const jobs=new Set();let raf=0,prev=0;
const tick=n=>{raf=0;const t=n/1000,dt=Math.min(.05,t-prev||.016);prev=t;let live=false;for(const j of jobs)if(j.on&&(j.dirty||!still)){j.dirty=false;j.run(still?j.t0:t,dt);live=true}if(live&&!still)raf=requestAnimationFrame(tick)};
const wake=()=>{if(!raf)raf=requestAnimationFrame(tick)};
export const whileSeen=(el,run,t0=4)=>{const j={run,on:false,dirty:true,t0};jobs.add(j);new IntersectionObserver(e=>{j.on=e[0].isIntersecting;j.dirty=true;wake()},{rootMargin:'15% 0px'}).observe(el);const poke=()=>{j.dirty=true;wake()};addEventListener('resize',poke);if(still)addEventListener('scroll',poke,{passive:true});return poke};
// 0..n along a tall section, eased toward the scroll position
export const progress=(el,n)=>{let p=null;return()=>{const b=el.getBoundingClientRect(),t=cl(-b.top/Math.max(1,b.height-innerHeight))*n*.9999;p=p==null||still||Math.abs(t-p)>1.6?t:p+(t-p)*.13;return p}};
export const stepper=(el,cb)=>{const st=$$('.st',el);let last=-1;return i=>{i=cl(i,0,st.length-1);if(i===last)return;last=i;st.forEach((s,k)=>{s.classList.toggle('on',k===i);s.inert=k!==i});cb&&cb(i)}};

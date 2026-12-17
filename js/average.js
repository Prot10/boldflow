// "What is the best average?" Two simulated regions that share a signal the EEG does not determine. Everything on screen is computed here.
(()=>{
const root=document.querySelector('.why'),cv=root.querySelector('canvas'),x=cv.getContext('2d'),steps=[...root.querySelectorAll('.st')],gR=root.querySelector('#guess'),mR=root.querySelector('#many');
const BLUE='#ff9350',INK='#ffdfae',SOFT='#9b9ba1',LT='#f3f1ec',EEG='#bcd3ff',still=matchMedia('(prefers-reduced-motion: reduce)').matches;
const N=121,K=200,SHOW=9,MS=[1,2,5,10,25,50,100,200];let sd=20261217;const rnd=()=>(sd=(sd*48271)%2147483647)/2147483647;
// smooth unit-variance signal, slow like BOLD
const wave=()=>{const c=Array.from({length:7},(_,i)=>[1.1+i*.95+rnd()*.7,rnd()*6.283,.6+rnd()*.6]);const v=Array.from({length:N},(_,i)=>c.reduce((s,[f,p,a])=>s+a*Math.sin(6.283*f*i/(N-1)+p),0));return norm(v)};
const mean=v=>v.reduce((a,b)=>a+b,0)/v.length,norm=v=>{const m=mean(v),s=Math.sqrt(mean(v.map(a=>(a-m)**2)));return v.map(a=>(a-m)/s)};
const corr=(a,b)=>{const p=norm(a),q=norm(b);return mean(p.map((v,i)=>v*q[i]))};
const m1=wave();let w=wave();{const r=corr(m1,w);w=norm(w.map((v,i)=>v-r*m1[i]))}const m2=m1.map((v,i)=>.2*v+Math.sqrt(1-.04)*w[i]);      // followed by the average: correlation .2
const D=Array.from({length:K},()=>{const s=wave(),a=wave(),b=wave();return[m1.map((v,i)=>.5*v+.92*s[i]+.22*a[i]),m2.map((v,i)=>.5*v+.92*s[i]+.22*b[i])]}); // shared part s: not determined by the EEG
const cum=[0,1].map(r=>{let c=new Array(N).fill(0);return D.map(d=>c=c.map((v,i)=>v+d[r][i]))});
const avg=(r,M)=>{const k=Math.floor(M),f=M-k,c=cum[r][k-1];return c.map((v,i)=>(v+(f&&k<K?f*D[k][r][i]:0))/M)};
const eeg=Array.from({length:4},()=>{let a=0,b=0;return Array.from({length:700},()=>{b=b*.86+(rnd()-.5);a=a*.55+b*.6+(rnd()-.5)*.7;return a})});
// instant whose nine values are well spread
let T0=0,bs=0;for(let i=22;i<52;i++){const v=D.slice(0,SHOW).map(d=>d[0][i]),s=mean(v.map(a=>(a-mean(v))**2));if(s>bs&&Math.abs(mean(v))<.5){bs=s;T0=i}}
const V=D.slice(0,SHOW).map(d=>d[0][T0]),VM=mean(V),err=g=>mean(V.map(v=>(v-g)**2)),EM=err(VM);
const cl=(v,a=0,b=1)=>Math.max(a,Math.min(b,v)),sm=t=>{t=cl(t);return t*t*(3-2*t)},mix=(a,b,t)=>a+(b-a)*t;
let W,H,pos=0,tgt=0,gU=null,mU=null,last=-1;
const size=()=>{const d=Math.min(devicePixelRatio||1,2),b=cv.getBoundingClientRect();W=b.width;H=b.height;cv.width=W*d;cv.height=H*d;x.setTransform(d,0,0,d,0,0)};
const line=(v,X,Y,c,lw,al,n=N)=>{if(al<=.003)return;x.globalAlpha=al;x.strokeStyle=c;x.lineWidth=lw;x.lineJoin='round';x.beginPath();for(let i=0;i<n;i++)x.lineTo(X(i),Y(v[i]));x.stroke();x.globalAlpha=1};
const txt=(s,a,b,c=SOFT,al=1,sz=fs,wt=500,an='left')=>{if(al<=.01)return;x.globalAlpha=al;x.fillStyle=c;x.font=`${wt} ${sz}px Mona,system-ui,sans-serif`;x.textAlign=an;x.fillText(s,a,b);x.globalAlpha=1};let fs=16;
function draw(){
 const narrow=W<620;fs=narrow?13:Math.max(15,Math.min(19,W*.02));x.clearRect(0,0,W,H);
 const b=Math.min(3,Math.floor(pos)),f=pos-b,o1=1-sm((pos-.68)/.15),in1=sm((pos-.85)/.15),o2=1-sm((pos-1.68)/.15),in2=sm((pos-1.85)/.15); // in1: error view, in2: link view
 // guess and number of samples follow the scroll until the reader takes over
 const g=gU??mix(VM+1.75,VM,sm((pos-1.02)/.5)),lm=mU!=null?Math.log(mU):Math.log(K)*(pos<3?sm((pos-2.1)/.55):1-sm((pos-3.02)/.3)),M=cl(Math.exp(lm),1,K);
 const top=H*(narrow?.2:.17)*(1),full=W,left=mix(full,narrow?W*.5:W*.53,in2),ph=(H-top)/2,amp=ph*.145,X=i=>i/(N-1)*left;
 // EEG: one recording, always the same
 eeg.forEach((e,k)=>{x.globalAlpha=.85;x.strokeStyle=EEG;x.lineWidth=1.1;x.beginPath();const y=top*(.34+.13*k);for(let i=0;i<700;i++)x.lineTo(i/699*W,y+e[i]*top*.032);x.stroke();x.globalAlpha=1});
 txt('EEG of one scan',0,fs*1.0,EEG,1);
 // the 32 s window slides; the fMRI value it predicts sits at its end
 if(o2>.01){const Tn=mix(N*.16,T0,sm(pos/.6)),xe=X(Tn),ww=Math.min(W*.13,xe),y0=Math.max(top*.2,fs*1.3),y1=top*.86;x.globalAlpha=o2*.13;x.fillStyle=EEG;x.fillRect(xe-ww,y0,ww,y1-y0);x.globalAlpha=o2;x.strokeStyle=EEG;x.lineWidth=1.5;x.strokeRect(xe-ww,y0,ww,y1-y0);x.globalAlpha=o2*.45*o1;x.setLineDash([3,5]);x.beginPath();x.moveTo(xe,y1);x.lineTo(xe,top+ph*1.8);x.stroke();x.setLineDash([]);x.globalAlpha=1;txt('32 s',xe+7,y1+fs*.75,EEG,o2,fs*.9,600)}
 const cy=[top+ph*.54,top+ph*1.5],Y=r=>v=>cy[r]-v*amp,C=[BLUE,INK],nm=['Region 1','Region 2'];
 const show=Math.round(mix(1,SHOW,sm(pos/.45)));
 for(const r of[0,1]){const vis=r?Math.max(o1,in2):1;
  for(let k=0;k<SHOW;k++){const on=k<show?1:0;line(D[k][r],X,Y(r),C[r],1.5,on*(r?o1:mix(.2,.5,o1))*o2)}
  line(D[0][r],X,Y(r),C[r],3.4,o1); // one sample, the same in both regions
  txt(nm[r],0,cy[r]-ph*.4,C[r],vis,fs,600)}
 // error view: literal squares from the guess to each possible value
 const e=in1*o2;if(e>.01){const px=X(T0),S=amp;
  line(avg(0,SHOW),X,Y(0),BLUE,3.5,e*sm((pos-1.5)/.12));
  V.forEach(v=>{const s=(v-g)*S,h=Math.abs(s);x.globalAlpha=.13*e;x.fillStyle=BLUE;x.fillRect(px,Math.min(Y(0)(v),Y(0)(g)),h,h);x.globalAlpha=.55*e;x.strokeStyle=BLUE;x.lineWidth=1;x.strokeRect(px,Math.min(Y(0)(v),Y(0)(g)),h,h);x.globalAlpha=e;x.beginPath();x.arc(px,Y(0)(v),4,0,7);x.fill()});
  x.globalAlpha=e;x.strokeStyle=LT;x.lineWidth=2.5;x.beginPath();x.moveTo(px-W*.07,Y(0)(g));x.lineTo(px+W*.3,Y(0)(g));x.stroke();x.fillStyle=LT;x.beginPath();x.arc(px,Y(0)(g),7,0,7);x.fill();x.globalAlpha=1;txt('guess',px-W*.07-8,Y(0)(g)+fs*.35,LT,e,fs,600,'right');
  // error as a function of the guess
  const bx=narrow?W*.14:W*.16,bw=narrow?W*.72:W*.6,by=H-fs*2.2,bh=ph*.62,gx=q=>bx+(q-(VM-2))/4*bw,ey=q=>by-(err(q)/(EM+4))*bh;
  x.globalAlpha=e;x.strokeStyle=SOFT;x.lineWidth=1;x.beginPath();x.moveTo(bx,by);x.lineTo(bx+bw,by);x.stroke();x.strokeStyle=BLUE;x.lineWidth=3;x.beginPath();for(let i=0;i<=80;i++){const q=VM-2+i/20;x.lineTo(gx(q),ey(q))}x.stroke();
  x.setLineDash([4,5]);x.strokeStyle=SOFT;x.lineWidth=1.2;x.beginPath();x.moveTo(gx(VM),by);x.lineTo(gx(VM),ey(VM));x.stroke();x.setLineDash([]);
  x.fillStyle=LT;x.beginPath();x.arc(gx(g),ey(g),8,0,7);x.fill();x.globalAlpha=1;txt('average',gx(VM),by+fs*1.4,LT,e,fs,600,'center');txt('Squared error',0,by-bh-fs*.2,SOFT,e);txt(err(g).toFixed(2),gx(g)+(g>VM?-14:14),ey(g)-12,LT,e,fs*1.25,600,g>VM?'right':'left')}
 // link view: one signal per region and the cloud they draw together
 if(in2>.01){const a=avg(0,M),c=avg(1,M),r=corr(a,c);line(a,X,Y(0),BLUE,3.2,in2);line(c,X,Y(1),INK,3.2,in2);
  const sx=narrow?W*.58:W*.6,sw=W-sx,s=Math.min(sw,(H-top)*.62),ox=sx+sw/2,oy=top+(H-top)*.44,u=s/5.6;
  x.globalAlpha=in2*.9;x.strokeStyle='#ffffff30';x.lineWidth=1;x.beginPath();x.moveTo(ox-s/2,oy);x.lineTo(ox+s/2,oy);x.moveTo(ox,oy-s/2);x.lineTo(ox,oy+s/2);x.stroke();
  // ellipse of the covariance
  const ma=mean(a),mc=mean(c),vA=mean(a.map(v=>(v-ma)**2)),vC=mean(c.map(v=>(v-mc)**2)),q=mean(a.map((v,i)=>(v-ma)*(c[i]-mc))),th=.5*Math.atan2(2*q,vA-vC),ro=Math.sqrt(((vA-vC)/2)**2+q*q),l1=(vA+vC)/2+ro,l2=(vA+vC)/2-ro;
  x.globalAlpha=in2*.16;x.fillStyle=BLUE;x.beginPath();x.ellipse(ox+ma*u,oy-mc*u,2*Math.sqrt(l1)*u,2*Math.sqrt(Math.max(l2,0))*u,-th,0,7);x.fill();
  x.globalAlpha=in2*.85;x.fillStyle=BLUE;for(let i=0;i<N;i++){x.beginPath();x.arc(ox+a[i]*u,oy-c[i]*u,narrow?2:3,0,7);x.fill()}x.globalAlpha=1;
  txt('Region 1',ox+s/2,oy+fs*1.4,BLUE,in2,fs,600,'right');txt('Region 2',ox-8,oy-s/2+fs*.8,INK,in2,fs,600,'right');
  const big=narrow?30:Math.min(76,W*.075);txt(r.toFixed(2),ox,H-fs*2.1,LT,in2,big,500,'center');txt(narrow?'correlation':'link strength (correlation)',ox,H-fs*.5,SOFT,in2,fs*.95,500,'center')}
 // text side
 const act=Math.min(3,Math.floor(pos+.15));if(act!==last){last=act;steps.forEach((s,i)=>{s.classList.toggle('on',i===act);s.inert=i!==act});gU=mU=null}
 gR.value=g-VM;const mi=MS.reduce((p,v,i)=>Math.abs(Math.log(v)-lm)<Math.abs(Math.log(MS[p])-lm)?i:p,0);
 root.querySelectorAll('.many').forEach(e=>{if(mU==null)e.value=mi});root.querySelectorAll('.mval').forEach(e=>e.textContent=Math.round(M)===1?'1 trajectory':Math.round(M)+' trajectories averaged');
 root.querySelectorAll('.frac').forEach(e=>e.textContent=+(100/M).toFixed(1)+'%');
}
const read=()=>{const b=root.getBoundingClientRect();tgt=cl(-b.top/(b.height-innerHeight))*3.999};
let raf;const loop=()=>{pos=still?tgt:Math.abs(tgt-pos)<.001?tgt:pos+(tgt-pos)*.14;draw();raf=pos!==tgt?requestAnimationFrame(loop):0},kick=()=>{read();if(!raf)raf=requestAnimationFrame(loop)};
addEventListener('scroll',kick,{passive:true});new ResizeObserver(()=>{size();kick();draw()}).observe(cv);
gR.addEventListener('input',()=>{gU=VM+ +gR.value;draw()});root.querySelectorAll('.many').forEach(e=>e.addEventListener('input',()=>{mU=MS[+e.value];draw()}));
let dr=false;const setG=e=>{const b=cv.getBoundingClientRect(),top=H*(W<620?.2:.17),ph=(H-top)/2;gU=cl((top+ph*.54-(e.clientY-b.top))/(ph*.145),VM-2,VM+2);draw()};
cv.addEventListener('pointerdown',e=>{if(last===1){dr=true;cv.setPointerCapture(e.pointerId);setG(e)}});cv.addEventListener('pointermove',e=>dr&&setG(e));cv.addEventListener('pointerup',()=>dr=false);
document.fonts.ready.then(()=>{size();read();pos=tgt;draw()});window.WHY={corrAt:M=>corr(avg(0,M),avg(1,M)),EM,VM,err};
})();

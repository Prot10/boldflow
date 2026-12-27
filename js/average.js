// Why averaging loses the network. Two simulated regions that share a signal the EEG does not determine.
// One time axis: the EEG on top, the fMRI scans it allows below, one per row, both regions in the same row.
import{$,$$,View,whileSeen,progress,stepper,rng,mean,norm,corr,C,TAU,sm,mix,cl,rgba,text,still,DISPLAY}from'./core.js';
const el=$('.why'),V=new View($('canvas',el)),tx=$('.text',el),gR=$('#guess'),pos=progress(el,4);
const N=121,K=200,MS=[1,2,5,10,25,50,100,200],r=rng(20261217);
const wave=()=>{const c=Array.from({length:7},(_,i)=>[1.1+i*.95+r()*.7,r()*TAU,.6+r()*.6]);return norm(Array.from({length:N},(_,i)=>c.reduce((s,[f,p,a])=>s+a*Math.sin(TAU*f*i/(N-1)+p),0)))};
const m1=wave();let w=wave();{const q=corr(m1,w);w=norm(w.map((v,i)=>v-q*m1[i]))}const m2=m1.map((v,i)=>.2*v+Math.sqrt(1-.04)*w[i]); // what the EEG determines: correlation .2
const D=Array.from({length:K},()=>{const s=wave(),a=wave(),b=wave();return[m1.map((v,i)=>.5*v+.92*s[i]+.22*a[i]),m2.map((v,i)=>.5*v+.92*s[i]+.22*b[i])]}),RR=D.map(d=>corr(d[0],d[1])); // shared part s: not determined by the EEG
const cum=[0,1].map(k=>{let c=new Array(N).fill(0);return D.map(d=>c=c.map((v,i)=>v+d[k][i]))});
// trajectories are other draws from the same range (the same 200, starting at draw 151), so one trajectory is never the scan shown before it.
// Of the 398 orders of the 200 draws, this is the one whose links fall steadily and stay closest to the simulation's expected values.
const DT=D.map((_,j)=>D[(151+j)%K]),cumT=[0,1].map(k=>{let c=new Array(N).fill(0);return DT.map(d=>c=c.map((v,i)=>v+d[k][i]))});
const avg=(k,M,T)=>{const n=Math.floor(M),f=M-n,c=(T?cumT:cum)[k][n-1],S=T?DT:D;return c.map((v,i)=>(v+(f&&n<K?f*S[n][k][i]:0))/M)};
const EEG=Array.from({length:4},()=>{let a=0,b=0;return Array.from({length:900},()=>{b=b*.86+(r()-.5);a=a*.55+b*.6+(r()-.5)*.7;return a})});
// a moment where the possible values are well spread
let T0=60,bs=0;for(let i=40;i<86;i++){const v=D.slice(0,5).map(d=>d[0][i]),s=mean(v.map(a=>(a-mean(v))**2));if(s>bs&&Math.abs(mean(v))<.5&&Math.max(...v.map(a=>Math.abs(a-mean(v))))<2.1){bs=s;T0=i}}
const val=(v,u)=>{const q=cl(u,0,N-1),i=Math.min(N-2,q|0);return mix(v[i],v[i+1],q-i)};
let gU=null,mU=null,geo=null;
const step=stepper(el,()=>{gU=mU=null});
const poke=whileSeen(el,t=>{if(!V.fit())return;const{W,H,x}=V,p=pos(),up=H>=W,P=tx.offsetLeft,cw=W-2*P,bot=tx.offsetTop-(up?16:Math.max(18,H*.035)),fs=Math.max(12,Math.min(19,up?W*.032:W*.0125));step(Math.min(3,Math.floor(p+.14)));
 const low=bot<300,rowsA=1-sm(p,.74,.9),fly=sm(p,.72,1.02),chart=sm(p,.9,1.06)*(1-sm(p,1.76,1.88)),pair=sm(p,1.85,1.97),win=1-sm(p,1.76,1.88);
 const line=(v,X,Y,c,lw,al)=>{if(al<.01)return;x.globalAlpha=al;x.strokeStyle=c;x.lineWidth=lw;x.lineJoin='round';x.beginPath();for(let i=0;i<N;i++)x.lineTo(X(i),Y(v[i]));x.stroke();x.globalAlpha=1},rule=(a,b,c,d,al)=>{x.globalAlpha=al;x.strokeStyle=C.ink;x.lineWidth=1;x.beginPath();x.moveTo(a,b);x.lineTo(c,d);x.stroke();x.globalAlpha=1},dot=(a,b,q,c,al=1)=>{x.globalAlpha=al;x.fillStyle=c;x.beginPath();x.arc(a,b,q,0,TAU);x.fill();x.globalAlpha=1};
 // --- time axis shared by everything
 const col=fs*4.6,y0=up?16:Math.max(20,H*.035),pw=up?cw:cw*.6,tw=mix(cw-col,pw,pair),X=i=>P+i/(N-1)*tw,sh=Math.max(low?34:46,(bot-y0)*.15),s0=y0+fs*1.5,s1=s0+sh,nE=low?3:4;
 text(x,'EEG of one scan',P,y0+fs*.7,{c:C.eeg,sz:fs,w:560});
 for(let k=0;k<nE;k++){x.strokeStyle=C.eeg;x.globalAlpha=.8;x.lineWidth=1.1;x.beginPath();for(let i=0;i<900;i++)x.lineTo(P+i/899*tw,s0+sh*(k+.5)/nE-EEG[k][i]*sh*.07);x.stroke()}x.globalAlpha=1;
 const sweep=still?T0:30+(N-34)*((t*.075)%1),tn=mix(sweep,T0,sm(p,.5,.7)),xc=X(tn),ww=Math.min(tw*.14,xc-P),edge=still?1:mix(Math.min(1,Math.min(sweep-30,N-4-sweep)/5),1,sm(p,.5,.7)),wa=win*cl(edge);
 if(wa>.01){x.globalAlpha=wa*.16;x.fillStyle=C.eeg;x.fillRect(xc-ww,s0-3,ww,sh+6);x.globalAlpha=wa;x.strokeStyle=C.eeg;x.lineWidth=1.5;x.strokeRect(xc-ww,s0-3,ww,sh+6);x.globalAlpha=1;text(x,'32 s',xc-ww/2,y0+fs*.7,{c:C.eeg,sz:fs,w:560,an:'center',al:wa*(xc-ww/2>P+fs*9?1:0)})}
 // --- 1: the scans this EEG allows, one per row
 const r0=s1+fs*(low?2.1:2.9),n=Math.max(4,Math.min(7,Math.floor((bot-r0)/(low?30:44)))),rh=(bot-r0)/n,am=rh*.2,cy=k=>r0+rh*(k+.5),VA=D.slice(0,n).map(d=>d[0][T0]),VM=mean(VA),err=g=>mean(VA.map(v=>(v-g)**2)),EM=err(VM);
 if(rowsA>.01){text(x,'fMRI scans it allows',P,r0-fs*.55,{c:C.ink,sz:fs,w:560,al:rowsA});let lx=P+fs*(up?11:11.5);for(const[s,c]of[['Region 1',C.r1],['Region 2',C.r2]]){text(x,s,lx,r0-fs*.55,{c,sz:fs,w:560,al:rowsA});lx+=fs*5.4}text(x,'link',P+cw,r0-fs*.55,{c:C.soft,sz:fs,an:'right',al:rowsA});
  for(let k=0;k<n;k++){const a=rowsA*(still?1:sm(p+.35,k*.03,k*.03+.12)),Y=v=>cy(k)-v*am;rule(P,r0+rh*(k+1),P+cw,r0+rh*(k+1),a*.1);line(D[k][1],X,Y,C.r2,2,a*.95);line(D[k][0],X,Y,C.r1,2,a);text(x,RR[k].toFixed(2),P+cw,cy(k)+fs*.4,{c:C.ink,sz:fs*1.1,w:500,an:'right',al:a})}
  x.globalAlpha=rowsA*wa*.6;x.strokeStyle=C.eeg;x.lineWidth=1;x.setLineDash([3,5]);x.beginPath();x.moveTo(xc,s1+4);x.lineTo(xc,bot);x.stroke();x.setLineDash([]);x.globalAlpha=1}
 // --- 2: the values of one moment on one axis, and the error of a guess above them
 const ay=bot-fs*2.1,ct=s1+fs*(low?1:2),room=up?cw-fs*6.6:cw*.64,u=Math.min(room/5.2,(ay-ct)/3.75),bw=u*5.2,bx=up?P:P+(room-bw)/2,gx=v=>bx+bw/2+(v-VM)*u,ch=ay-ct-fs*1.2,ey=q=>ay-fs*1.2-err(q)/(EM+6.2)*ch,g=gU??mix(VM+1.8,VM,sm(p,1.12,1.55));geo={bx,bw,u,VM,ct,ay};
 if(chart>.01){rule(bx,ay,bx+bw,ay,chart*.35);
  for(const v of VA){const a=Math.min(gx(v),gx(g)),s=Math.abs(gx(v)-gx(g)),q=Math.min(s,ay-ct);x.globalAlpha=chart*.09;x.fillStyle=C.r1;x.fillRect(a,ay-q,s,q);x.globalAlpha=chart*.32;x.strokeStyle=C.r1;x.lineWidth=1;x.strokeRect(a,ay-q,s,q)}x.globalAlpha=1;
  x.globalAlpha=chart;x.strokeStyle=C.ink;x.lineWidth=2.6;x.beginPath();for(let i=0;i<=80;i++){const q=VM-2.45+i*4.9/80;x.lineTo(gx(q),ey(q))}x.stroke();x.globalAlpha=1;
  x.globalAlpha=chart*.8;x.strokeStyle=C.ink;x.lineWidth=1.4;x.beginPath();x.moveTo(gx(g),ay);x.lineTo(gx(g),ey(g));x.stroke();x.globalAlpha=1;dot(gx(g),ey(g),8,C.ink,chart);
  const bg=up?Math.min(44,W*.1):Math.min(96,W*.055),ex=up?P+cw:P+cw-cw*.16,ya=up?ct+bg:(ct+ay)/2+bg*.2;text(x,err(g).toFixed(2),ex,ya,{c:C.ink,sz:bg,w:400,f:DISPLAY,an:up?'right':'center',al:chart});text(x,'squared error',ex,ya+fs*1.6,{sz:fs,an:up?'right':'center',al:chart});
  const mid=Math.abs(g-VM)<.06;text(x,mid?'guess = average':'guess',gx(g),ay+fs*1.7,{c:C.ink,sz:fs,w:600,an:'center',al:chart});if(!up)text(x,'value of Region 1',P,ay+fs*1.7,{c:C.r1,sz:fs,w:560,al:chart})}
 const da=win*cl(edge);if(p<1.9)for(let k=0;k<n;k++){const v=mix(val(D[k][0],tn),VA[k],fly),ya=cy(k)-v*am,v2=val(D[k][1],tn);dot(mix(xc,gx(VA[k]),fly),mix(ya,ay,fly),mix(4,6.5,fly),C.r1,da);dot(xc,cy(k)-v2*am,4,C.r2,da*rowsA)}
 // --- 3 and 4: both regions on one axis, for one scan or for the average of many
 if(pair>.01){const lm=mU!=null?Math.log(mU):Math.log(K)*(p<3?sm(p,2.2,2.66):1-sm(p,3.02,3.34)),M=cl(Math.exp(lm),1,K),tj=p+.14>=3,a=avg(0,M,tj),b=avg(1,M,tj),q=corr(a,b),one=Math.round(M)===1,t0=s1+fs*(low?2.1:2.9);
  const ph=up?(bot-t0)*.5:bot-t0,py=t0+ph*.5,pa=Math.min(ph/6.1,pw*.075),Y=v=>py-v*pa;
  text(x,tj?(one?'One trajectory':'Average of '+Math.round(M)+' trajectories'):(one?'One fMRI scan':'Average of '+Math.round(M)+' scans'),P,t0-fs*.55,{c:C.ink,sz:fs,w:560,al:pair});rule(P,py,P+pw,py,pair*.16);
  {const d=tj?DT[0]:D[0];line(d[1],X,Y,C.r2,1.2,pair*.2);line(d[0],X,Y,C.r1,1.2,pair*.2)}line(b,X,Y,C.r2,3.2,pair);line(a,X,Y,C.r1,3.2,pair);
  {let lx=P+pw;for(const[s,c]of[['Region 2',C.r2],['Region 1',C.r1]]){text(x,s,lx,t0-fs*.55,{c,sz:fs,w:560,an:'right',al:pair});lx-=fs*5.2}}
  // the same two signals against each other, with the link they form
  const big=up?Math.min(64,W*.13):Math.min(96,W*.055),s=up?Math.min(cw*.46,bot-t0-ph-fs*.8):low?Math.min(cw*.17,bot-t0+fs):Math.min(cw*.32,bot-t0-big*1.35-fs),ox=up?P+s/2:low?P+cw-s/2:P+cw-cw*.16,oy=up?bot-s/2:low?bot-s/2:t0+s/2-fs*.6,k=s/6;
  rule(ox-s/2,oy,ox+s/2,oy,pair*.22);rule(ox,oy-s/2,ox,oy+s/2,pair*.22);const ma=mean(a),mb=mean(b),va=mean(a.map(v=>(v-ma)**2)),vb=mean(b.map(v=>(v-mb)**2)),co=mean(a.map((v,i)=>(v-ma)*(b[i]-mb))),th=.5*Math.atan2(2*co,va-vb),ro=Math.hypot((va-vb)/2,co),l1=(va+vb)/2+ro,l2=Math.max(0,(va+vb)/2-ro);
  x.globalAlpha=pair*.16;x.fillStyle=C.r1;x.beginPath();x.ellipse(ox+ma*k,oy-mb*k,2*Math.sqrt(l1)*k,2*Math.sqrt(l2)*k,-th,0,TAU);x.fill();x.globalAlpha=1;for(let i=0;i<N;i++)dot(ox+a[i]*k,oy-b[i]*k,up||low?2:2.8,C.r1,pair*.85);
  const side=up||low,nx=up?P+cw:low?ox-s/2-fs*1.4:ox,an=side?'right':'center';text(x,q.toFixed(2),nx,side?oy+big*.2:bot-fs*1.5,{c:C.ink,sz:big,w:400,f:DISPLAY,an,al:pair});text(x,low?'link':up?'link (correlation)':'link between them (correlation)',nx,side?oy+big*.2+fs*1.6:bot-fs*.1,{sz:fs,an,al:pair});
  const mi=MS.reduce((c,v,i)=>Math.abs(Math.log(v)-lm)<Math.abs(Math.log(MS[c])-lm)?i:c,0);$$('.many',el).forEach(e=>{if(mU==null)e.value=mi});$$('.mval',el).forEach((e,i)=>{const w=i?'trajector':'scan';e.textContent=one?'1 '+w+(i?'y':''):Math.round(M)+' '+w+(i?'ies':'s')+' averaged'});$$('.frac',el).forEach(e=>e.textContent=+(100/M).toFixed(1)+'%')}
 if(gU==null)gR.value=g-VM;
},3);
gR.addEventListener('input',()=>{gU=geo.VM+ +gR.value;poke()});$$('.many',el).forEach(e=>e.addEventListener('input',()=>{mU=MS[+e.value];poke()}));
let dr=false;const cv=V.cv,set=e=>{gU=cl(geo.VM+(e.clientX-cv.getBoundingClientRect().left-geo.bx-geo.bw/2)/geo.u,geo.VM-2,geo.VM+2);gR.value=gU-geo.VM;poke()};
cv.addEventListener('pointerdown',e=>{if($$('.st',el)[1].classList.contains('on')){dr=true;cv.setPointerCapture(e.pointerId);set(e)}});cv.addEventListener('pointermove',e=>dr&&set(e));for(const n of['pointerup','pointercancel'])cv.addEventListener(n,()=>dr=false);

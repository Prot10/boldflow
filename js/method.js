// The whole method as one drawing, with a camera that walks along it.
import{$,View,whileSeen,progress,stepper,rng,gauss,mean,norm,corr,C,TAU,sm,mix,cl,rgba,hot,text,still,FONT,DISPLAY}from'./core.js';
const el=$('.method'),V=new View($('canvas',el)),pos=progress(el,6),step=stepper(el),r=rng(4242),g=gauss(r);
const eegRamp=(v,a=1)=>{v=cl(v);return`rgba(${Math.round(mix(11,62,v))},${Math.round(mix(19,232,v))},${Math.round(mix(17,160,v))},${a})`};
// ---- station 1: 26 traces, patches, spectra
const N=26,L=900,EE=Array.from({length:N},(_,k)=>{let b=0,c=0;const p=r()*TAU;return Array.from({length:L},(_,i)=>{b=b*.8+g()*.2;c=c*.97+g()*.03;const en=Math.max(0,Math.sin(i*.013+k*.16+p*.2));return b*.75+c*1.1+en*.75*Math.sin(i*.33+k*.5)})});
const SC=[[26,5],[14,9],[7,16],[4,28]].map(([nx,ny])=>Array.from({length:nx},(_,i)=>Array.from({length:ny},(_,j)=>{const t=i/nx,f=j/ny;return cl(.9*Math.exp(-f*3.4)*(.55+.45*Math.sin(t*9+f*3))+.75*Math.exp(-(((f-.34)/.09)**2))*Math.max(0,Math.sin(t*12+1))**2+.14*r())})));
// ---- stations 2 and 3: two regions, a source without links and the linked target; velocity in closed form
const VAR=[{m:[0,0],k:1},{m:[-.6,.42],k:.66},{m:[.42,.3],k:.84}]; // the cloud for three different EEG windows
const G=[[.3,[-.86,-.62],[.21,.06,.24]],[.42,[.02,.08],[.22,.08,.25]],[.28,[.88,.56],[.2,.05,.25]]]; // weight, mean, cov xx xy yy
const mm=[0,1].map(i=>G.reduce((s,q)=>s+q[0]*q[1][i],0)),S0=[0,1].map(i=>G.reduce((s,q)=>s+q[0]*(q[2][i*2]+(q[1][i]-mm[i])**2),0)); // source: right mean, right spread, no link
const vel=(z,t)=>{let W=0,vx=0,vy=0;const u=1-t;for(const[w,m,[a,b,c]]of G){const A=u*u*S0[0]+t*t*a,B=t*t*b,D=u*u*S0[1]+t*t*c,det=A*D-B*B,dx=z[0]-u*mm[0]-t*m[0],dy=z[1]-u*mm[1]-t*m[1],ix=(D*dx-B*dy)/det,iy=(A*dy-B*dx)/det,p=w/Math.sqrt(det)*Math.exp(-.5*(dx*ix+dy*iy));W+=p;vx+=p*(m[0]-mm[0]+(t*a-u*S0[0])*ix+t*b*iy);vy+=p*(m[1]-mm[1]+t*b*ix+(t*c-u*S0[1])*iy)}return[vx/W,vy/W]};
const Z0=Array.from({length:520},()=>{const c=()=>{let v;do v=g();while(Math.abs(v)>2.3);return v};return[c(),c()]});{const a=Z0.map(q=>q[0]),b=Z0.map(q=>q[1]),ma=mean(a),mb=mean(b),k=mean(a.map((v,i)=>(v-ma)*(b[i]-mb)))/mean(a.map(v=>(v-ma)**2));Z0.forEach(q=>q[1]-=k*(q[0]-ma))} // the source has no link by construction: take out the chance correlation of these 520 points, so step 0 reads 0.00
const Z=Z0.map(q=>{let z=[mm[0]+Math.sqrt(S0[0])*q[0],mm[1]+Math.sqrt(S0[1])*q[1]];const p=[z];for(let s=0;s<50;s++){const v=vel(z,s/50);z=[z[0]+v[0]/50,z[1]+v[1]/50];p.push(z)}return p});
const CR=Array.from({length:51},(_,s)=>corr(Z.map(p=>p[s][0]),Z.map(p=>p[s][1])));
const at=(p,t)=>{const q=cl(t)*50,i=Math.min(49,q|0),f=q-i;return[mix(p[i][0],p[i+1][0],f),mix(p[i][1],p[i+1][1],f)]};
const PAIR=Array.from({length:46},()=>{let u=r(),k=0;while(k<2&&u>G[k][0]){u-=G[k][0];k++}const[,m,[a,b,c]]=G[k],l=Math.sqrt(a),e=g(),h=g();return{z:[mm[0]+Math.sqrt(S0[0])*g(),mm[1]+Math.sqrt(S0[1])*g()],y:[m[0]+l*e,m[1]+b/l*e+Math.sqrt(c-b*b/a)*h],o:r()}});
// ---- station 4: regions in groups, blocks of four volumes, curves, matrix
const RG=24,TT=64,wv=()=>{const f=Array.from({length:6},(_,i)=>[1.5+i*1.6+r(),r()*TAU,.5+r()*.6]);return norm(Array.from({length:TT},(_,t)=>f.reduce((s,[q,p,a])=>s+a*Math.sin(TAU*q*t/TT+p),0)))},base=[wv(),wv(),wv(),wv()];
const Y=Array.from({length:RG},(_,i)=>{const n=i/6|0,o=wv();return norm(base[n].map((v,t)=>v*.86+base[(n+1)%4][t]*(n%2?.35:-.2)+o[t]*.42))}),FC=Y.map(a=>Y.map(b=>corr(a,b)));
const ST=[0,1060,2110],Q1=-240,Q2=-490; // the drawing is laid out at 1300 and 2600, then pulled together
whileSeen(el,t=>{if(!V.fit())return;const{W,H,x}=V,nar=W<=1100&&H>=W,low=H<560,p=pos();step(Math.min(5,Math.floor(p+.14)));
 const gh=nar?$('.text',el).offsetTop-14:H*(low?.58:.66),top=nar?10:H*.03,fs=nar?(W>600?16:W<370?10.5:12.5):low?12:Math.max(14,Math.min(20,W/96));
 const cam=[0,1,1,1,2,3],a=Math.min(5,p|0),b=Math.min(5,a+1),k=sm(p-a,.72,1);
 const sc=i=>cam[i]===3?(nar?Math.min(W/1390,gh/1230):W/3130):Math.min(W/(nar?[1090,640,1110][cam[i]]:1180),gh/(nar&&cam[i]===1?700:600)),cx0=i=>cam[i]===3?(nar?-29:915):ST[cam[i]]+(nar?[-29,0,6][cam[i]]:0);const S=Math.exp(mix(Math.log(sc(a)),Math.log(sc(b)),k)),X0=mix(cx0(a),cx0(b),k),ov=sm(p,4.75,5.1),lf=1-sm(p,4.55,4.74),q1=mix(Q1,nar?-1667:Q1-130,ov),q2=mix(Q2,nar?-2505:Q2-260,ov),e1=130*ov,io=nar?1-ov:1;
 let dx=0,dy=0,near=1;const nr=c=>near=1-sm(Math.abs(X0-c),260,620);const X=u=>W/2+(u+dx-X0)*S,YY=v=>top+gh/2+(v+dy)*S+(nar?0:ov*H*.05),vis=(a,b,d,e=0)=>{dx=d;dy=e*(nar?ov:0);return X(b)>-40&&X(a)<W+40},ln=(w)=>Math.max(.6,w*Math.min(1,S*1.1));
 const path=(pts,c,w=1.5,al=1)=>{x.globalAlpha=al;x.strokeStyle=c;x.lineWidth=ln(w);x.beginPath();pts.forEach((q,i)=>i?x.lineTo(X(q[0]),YY(q[1])):x.moveTo(X(q[0]),YY(q[1])));x.stroke();x.globalAlpha=1};
 const lab=(s,u,v,o={})=>text(x,s,X(u),YY(v),{sz:fs,...o,al:(o.al??1)*lf*near});
 // wires between stations, with a pulse running along them
 const wire=(q,c,ph,wa=1)=>{if(wa<.01)return;const f=s=>{const[a,b,d,e]=q,u=1-s;return[u*u*u*a[0]+3*u*u*s*b[0]+3*u*s*s*d[0]+s*s*s*e[0],u*u*u*a[1]+3*u*u*s*b[1]+3*u*s*s*d[1]+s*s*s*e[1]]},P=Array.from({length:33},(_,i)=>f(i/32));path(P,c,1.4,.45*wa);for(let j=0;j<3;j++){const s=((t*.35+ph+j/3)%1+1)%1,o=f(s);x.fillStyle=c;x.globalAlpha=wa*Math.sin(Math.PI*s);x.beginPath();x.arc(X(o[0]),YY(o[1]),Math.max(1.6,3.4*S),0,7);x.fill()}x.globalAlpha=1};
 if(vis(-560,640,0,-300)){nr(0);const x0=-520,x1=-190,i0=sm(p,.0,.25);
  for(let i=0;i<=32;i+=1){const u=mix(x0,x1,i/32);path([[u,-236],[u,236]],C.ink,1,i%8?.05:.13)}
  for(let c=0;c<N;c++){const P=[];for(let i=0;i<=230;i++){const j=(i*2+Math.floor(t*38))%L;P.push([mix(x0,x1,i/230),-222+c*17.8-EE[c][j]*9])}path(P,C.eeg,1.15,.55+.4*Math.abs(Math.sin(c*2.2)))}
  lab('32 seconds, 26 electrodes',x0,262,{c:C.eeg});
  wire([[-178,-60],[-120,-60],[-120,-140],[-62,-140]],C.eeg,0);wire([[-178,60],[-120,60],[-120,140],[-62,140]],C.eeg,.4);
  // patches of time and electrode, read by attention
  const nx=11,ny=6,pw=46,ph=31,bx=-50,by=-236;const fx=(t*1.4)%nx|0,fy=(t*.46|0)*2%ny;
  for(let i=0;i<nx;i++)for(let j=0;j<ny;j++){const d=Math.hypot((i-fx)*.75,(j-fy)*1.2),hi=Math.exp(-d*d*.16)*(.6+.4*Math.sin(i*7+j*3)),u=bx+i*pw,v=by+j*ph;x.fillStyle=eegRamp(.06+.4*Math.max(0,hi));x.fillRect(X(u),YY(v),(pw-4)*S,(ph-4)*S);if(S>.35){const P=[];for(let q=0;q<=20;q++)P.push([u+4+q*1.7,v+13.5-EE[j*4][i*52+q*2]*6]);path(P,C.eeg,1.2,.5+.5*Math.max(0,hi))}}
  lab('Time and electrodes',bx,by-13,{c:C.ink,w:560});lab('pretrained on 60,000+ hours of EEG',bx+(nar?150:170)/Math.max(S,.5)*1,by-13,{al:nar||low?0:1});
  // spectra at four window lengths: sharp in time or sharp in frequency
  const fw=116,fh=150,fy0=62;SC.forEach((m,q)=>{const u0=bx+q*(fw+11.5),cw=fw/m.length,ch=fh/m[0].length,sw=((t*.16+q*.07)%1)*m.length;m.forEach((col,i)=>col.forEach((z,j)=>{x.fillStyle=eegRamp(z*(.62+.5*Math.exp(-((i-sw)**2)/(m.length*.3))));x.fillRect(X(u0+i*cw),YY(fy0+fh-(j+1)*ch),Math.max(.6,(cw-1)*S),Math.max(.6,(ch-1)*S))}));if(!nar||S>.5)lab(['0.5 s','1 s','2 s','4 s'][q],u0,fy0+fh+21,{})});
  lab('Frequencies',bx,fy0-13,{c:C.ink,w:560});
  if(io>.01){x.save();wire([[462,-140],[560-e1*.5,-140],[540-e1*.4,0],[640-e1,0]],C.eeg,.2,io);wire([[462,140],[560-e1*.5,140],[540-e1*.4,0],[640-e1,0]],C.eeg,.7,io);x.restore()}}
 // the two-region plane
 const O=[1300,0],U=118,PX=q=>O[0]+q[0]*U,PY=q=>O[1]-q[1]*U,flow=sm(p,2.02,2.72)*(p<3.02||p>=3.9?1:1),train=sm(p,2.85,3.05)*(1-sm(p,3.75,3.95));
 if(vis(760,1960,q1,310)){nr(1060);wire([[880,0],[910,0],[950,0],[1000,0]],C.eeg,.45,io);
  path([[1020,0],[1580,0]],C.ink,1,.2);path([[1300,-262],[1300,262]],C.ink,1,.2);
  // three EEG windows give three clouds; then the first one stays
  const cyc=(t*.32)%3,ci=cyc|0,cf=sm(cyc-ci,.62,1),set=sm(p,1.62,1.85),va=VAR[ci],vb=VAR[(ci+1)%3],in1=sm(p,.9,1.15),M=[0,1].map(i=>mix(mix(va.m[i],vb.m[i],cf),0,set)),K=mix(mix(va.k,vb.k,cf),1,set);
  const tau=p>=3.9?1:flow,TR=train;
  if(p<2.9){const e=1-sm(tau,0,.35);x.globalAlpha=.16*e*in1;x.fillStyle=C.eeg;for(const s of[1,2]){x.beginPath();x.ellipse(X(PX([mm[0]+M[0],0])),YY(PY([0,mm[1]+M[1]])),Math.sqrt(S0[0])*s*K*U*S,Math.sqrt(S0[1])*s*K*U*S,0,0,7);x.fill()}x.globalAlpha=1}
  // field
  const fa=(tau>0&&tau<1?Math.min(1,Math.min(tau,1-tau)*9):0)*(1-TR);if(fa>.01)for(let i=-9;i<=9;i++)for(let j=-8;j<=8;j++){const q=[i*.26,j*.26],v=vel(q,tau),m=Math.hypot(...v),l=Math.min(.2,m*.13);if(m<.05)continue;const d=[v[0]/m*l,v[1]/m*l];path([[PX(q),PY(q)],[PX([q[0]+d[0]]),PY([0,q[1]+d[1]])]],C.ink,1,.30*fa*Math.exp(-(q[0]**2+q[1]**2)*.12))}
  Z.forEach((z,i)=>{const q=at(z,tau),o=[mm[0]+(q[0]-mm[0])*mix(K,1,tau)+M[0]*(1-tau),mm[1]+(q[1]-mm[1])*mix(K,1,tau)+M[1]*(1-tau)],al=(i<520*in1?1:0)*(1-TR);if(al<=0)return;if(tau>.02&&tau<.995&&i<300){x.strokeStyle=hot(.35+.6*tau,.5);x.lineWidth=ln(1.1);x.beginPath();for(let s=0;s<=6;s++){const w=at(z,Math.max(0,tau-.16*(1-s/6)));x.lineTo(X(PX(w)),YY(PY(w)))}x.stroke()}x.globalAlpha=al*.9;x.fillStyle=tau<.02?C.eeg:mixc(C.eeg,hotHex(.5+.5*((i*37%100)/100)),sm(tau,0,.55));x.beginPath();x.arc(X(PX(o)),YY(PY(o)),Math.max(.9,(nar?3:2.7)*S),0,7);x.fill()});x.globalAlpha=1;
  // training: straight paths from guesses to measured signals
  if(TR>.01)PAIR.forEach(q=>{const s=((t*.22+q.o)%1),e=sm(s,0,.85),z=[mix(q.z[0],q.y[0],e),mix(q.z[1],q.y[1],e)],fd=TR*(1-sm(s,.92,1))*sm(s,0,.06);path([[PX(q.z),PY(q.z)],[PX(q.y),PY(q.y)]],C.ink,1,.17*TR);x.globalAlpha=TR;x.strokeStyle=C.eeg;x.lineWidth=ln(1.4);x.beginPath();x.arc(X(PX(q.z)),YY(PY(q.z)),Math.max(1.5,4*S),0,7);x.stroke();x.fillStyle=C.r1;x.beginPath();x.arc(X(PX(q.y)),YY(PY(q.y)),Math.max(1.5,4.4*S),0,7);x.fill();x.globalAlpha=fd;x.fillStyle=C.ink;x.beginPath();x.arc(X(PX(z)),YY(PY(z)),Math.max(1.5,3.6*S),0,7);x.fill();x.globalAlpha=1});
  x.save();x.lineJoin='round';x.lineWidth=5;x.strokeStyle=C.bg;x.globalAlpha=lf*near;x.font=`560 ${fs}px ${FONT}`;x.textAlign='right';x.strokeText('Region 1',X(1580),YY(nar?30:26));x.textAlign='left';x.strokeText('Region 2',X(1312),YY(-250));x.restore();lab('Region 1',1580,nar?30:26,{c:C.r1,w:560,an:'right'});lab('Region 2',1312,-250,{c:C.r2,w:560});
  const rx=nar?1020:1640,dim=in1*(1-sm(TR,0,.4))*(1-sm(p,3.62,3.8)*(p>3.5?1:0)),tl=sm(TR,.6,1);if(TR>.6){lab('starting point',rx,nar?-330:-248,{c:C.eeg,w:560,al:tl});lab('measured values',rx,(nar?-330:-248)+fs*1.35/S,{c:C.r1,w:560,al:tl})}
  const cr=CR[Math.round(tau*50)],big=nar?30:58;lab(nar?'correlation across points':'correlation',nar?rx+big*2.35/S:rx,nar?-314:28,{al:dim});if(!nar)lab('across points',rx,28+(fs+4)/S,{al:dim});text(x,(cr<-.005?'\u2212':'')+Math.abs(cr).toFixed(2),X(rx),YY(nar?-304:-22),{c:tau<.02?C.eeg:hotHex(.45+.5*cr),sz:big,w:400,f:DISPLAY,al:dim*lf*near});if(tau>0||p>1.9)lab('step '+Math.round(tau*50)+' of 50',nar?1580:rx,nar?262:28+2*(fs+4)/S,{al:dim*sm(p,1.9,2.02),an:nar?'right':'left'});
  if(p<2&&set<.5)lab(['EEG window 1','EEG window 2','EEG window 3'][(ci+(cf>.5?1:0))%3],1020,-240,{c:C.eeg,w:560,al:in1*(1-set*2)*(nar?0:1)});
  wire([[1600,0],[1660,0],[1760-e1,0],[1830-e1*.85,0]],C.r1,.1,io)}
 // blocks of four volumes slide, overlap and are averaged
 if(vis(2090,3160,q2,310)){nr(2110);const q=ov>0||p>=5?1:cl((p-3.7)/.92),nb=9,cw=23,rh=12,bx=2110,by=-236,ap=cl(q*2.2)*nb;
  for(let k=0;k<nb;k++){const a=cl(ap-k)*io;if(a<=0)continue;const v0=by+k*(rh*3+5);for(let j=0;j<4;j++)for(let i=0;i<3;i++){const z=Y[i*7][k+j]*.22+.45+.10*Math.sin(k*9+j*5+i);x.globalAlpha=a;x.fillStyle=hot(z);x.fillRect(X(bx+(k+j)*cw),YY(v0+i*rh-(1-a)*30),(cw-2)*S,(rh-1.5)*S);x.globalAlpha=1}}
  const av=sm(q,.36,.5);for(let j=0;j<nb+3;j++)for(let i=0;i<3;i++){x.globalAlpha=av*io;x.fillStyle=hot(Y[i*7][j]*.22+.45);x.fillRect(X(bx+j*cw),YY(176+i*15),(cw-2)*S,13.5*S)}x.globalAlpha=1;
  lab(nar||low?'4-volume blocks':'One block: four volumes',bx,by-14,{c:C.ink,w:560});lab(nar||low?'Averaged':'Neighbours averaged',bx,nar?262:246,{c:C.ink,w:560,al:av});
  const cu=sm(q,.45,.8),ux=2445,uw=270;for(let i=0;i<RG;i++){const P=[];for(let s=0;s<TT*cu;s++)P.push([ux+s/(TT-1)*uw,-222+i*18.6-Y[i][s]*6.5]);if(P.length>1)path(P,hotHex(.45+.5*((i/6|0)/3)),1.6,.95)}lab(nar||low?'All regions':'Every region, full length',ux,by-14,{c:C.ink,w:560,al:cu});
  const mx=2775,ms=13.6;FC.forEach((R,i)=>R.forEach((z,j)=>{const a=sm(q,.7+.2*(i+j)/48,.8+.2*(i+j)/48);if(a<=0)return;x.globalAlpha=a;x.fillStyle=z>0?hot(.08+.92*z*z*.9+.05):eegRamp(.04+.25*-z);x.fillRect(X(mx+j*ms),YY(-163+i*ms),(ms-1)*S,(ms-1)*S)}));x.globalAlpha=1;lab('Network',mx,-178,{c:C.ink,w:560,al:sm(q,.7,.85)})}
 if(ov>.01){const yy=nar?-272:-300,LB=[['EEG',-520],['Two encoders',-50],['Informed guess, then flow',1020],['Blocks',2110],['Trajectory',2445],['Network',2775]].filter(([s])=>!(nar&&s==='Blocks')).map(([s,u])=>{dx=u<600?0:u<2000?q1:q2;dy=nar?(u<600?-300:310)*ov:0;return{s,x0:X(u),y:YY(yy)}});
  // a label never runs into the next one on its row: it breaks at its comma first, then all labels shrink together
  x.save();x.font=`520 ${fs+1}px ${FONT}`;LB.forEach((l,i)=>{const nx=LB.slice(i+1).find(m=>Math.abs(m.y-l.y)<2);l.room=(nx?nx.x0:W-8)-l.x0-10;l.parts=x.measureText(l.s).width>l.room&&l.s.includes(', ')?l.s.split(', ').map((p,j,a)=>p+(j<a.length-1?',':'')):[l.s]});
  const k=Math.min(1,...LB.flatMap(l=>l.parts.map(p=>l.room/x.measureText(p).width)));x.restore();
  LB.forEach(l=>l.parts.forEach((p,j)=>text(x,p,l.x0,l.y+(nar?j:j+1-l.parts.length)*(fs+6)*k,{c:C.ink,sz:(fs+1)*k,w:520,al:ov})))}
 // neighbours fade at the sides
 if(ov<.99&&!nar)for(const s of[0,1]){const w=W*.13,q=x.createLinearGradient(s?W:0,0,s?W-w:w,0);q.addColorStop(0,`rgba(11,13,16,${1-ov})`);q.addColorStop(.35,`rgba(11,13,16,${.9*(1-ov)})`);q.addColorStop(1,'rgba(11,13,16,0)');x.fillStyle=q;x.fillRect(s?W-w:0,0,w,H)}
},5);
function mixc(a,b,t){const p=parseInt(a.slice(1),16),q=parseInt(b.slice(1),16);return`rgb(${[16,8,0].map(s=>Math.round(mix(p>>s&255,q>>s&255,t))).join()})`}
function hotHex(v){const m=hot(v).match(/\d+/g);return'#'+m.slice(0,3).map(n=>(+n).toString(16).padStart(2,'0')).join('')}


import{$,View,whileSeen,rng,gauss,C,TAU,sm,mix,cl,rgba,still}from'./core.js';import{Brain}from'./brain.js';
// 26 EEG traces run into the cortex; what comes out is fMRI activity
const el=$('.hero'),T=new View($('.hero .traces')),cvB=$('.hero .brain'),B=new View(cvB,true),br=new Brain(cvB);
const r=rng(77),g=gauss(r),L=4096,N=26;
const S=Array.from({length:N},(_,k)=>{const a=new Float32Array(L),f=[.011,.021,.034,.052].map(v=>[Math.round(v*(1+.35*r())*L)/L,r()*TAU,.5+r()]);let b=0;const br=Math.round((.045+.02*r())*L)/L;for(let i=0;i<L;i++){b=b*.72+g()*.28;const env=Math.max(0,Math.sin(TAU*3*i/L+k*.22)+.25*Math.sin(TAU*7*i/L+k));a[i]=b*.55+f.reduce((s,[q,p,w])=>s+w*.2*Math.sin(TAU*q*i+p),0)+env*.75*Math.sin(TAU*br*i+k*.35)}for(let i=0;i<60;i++)a[L-60+i]=mix(a[L-60+i],a[i],i/60);return a});
let mx=0,my=0,tx=0,ty=0;if(!still)addEventListener('pointermove',e=>{tx=e.clientX/innerWidth-.5;ty=e.clientY/innerHeight-.5},{passive:true});
const poke=whileSeen(el,(t)=>{if(!T.fit())return;const x=T.x,{W,H}=T,nar=W<=1100&&H>=W;mx+=(tx-mx)*.05;my+=(ty-my)*.05;const s=nar?Math.min(W*.4,H*.21):Math.min(W*.245,H*.39),cx=nar?W*.53:W*.715,cy=nar?H*.33:H*.435;
 const intro=still?1:sm(t-(poke.t??=t),.1,2.2);
 // one-second rulings, as on EEG paper: 32 columns, the window the model reads
 x.strokeStyle='rgba(255,255,255,.05)';x.lineWidth=1;x.beginPath();for(let i=1;i<32;i++){const a=Math.round(W*i/32)+.5;x.moveTo(a,0);x.lineTo(a,H)}x.stroke();
 const end=cx-s*.1,y0=nar?H*.1:H*.11,y1=nar?H*.55:H*.6;
 for(let k=0;k<N;k++){const u=k/(N-1),ya=mix(y0,y1,u),yb=cy+(u-.5)*s*1.05,gr=x.createLinearGradient(0,0,end,0);gr.addColorStop(0,rgba(C.eeg,.0));gr.addColorStop(.1,rgba(C.eeg,.5));gr.addColorStop(.7,rgba(C.eeg,.85));gr.addColorStop(1,rgba(C.r2,.95));x.strokeStyle=gr;x.lineWidth=nar?.9:1.15;x.globalAlpha=(.42+.58*Math.abs(Math.sin(k*2.4)))*intro;x.beginPath();const A=(y1-y0)/N*.62,off=t*46;
  for(let px=0;px<=end;px+=1.5){const q=px/end,c=sm(q,.45,1),i=(px*1.15-off)%L,ii=((i%L)+L)%L,i0=ii|0,v=S[k][i0]+(S[k][(i0+1)%L]-S[k][i0])*(ii-i0);x.lineTo(px,mix(ya,yb,c)+v*A*mix(1,.5,c))}x.stroke()}
 x.globalAlpha=1;
 B.fit();const net=[0,1,2,3,4,5].map(i=>(.16+.62*Math.pow(.5+.5*Math.sin(t*.55+i*1.9+Math.sin(t*.23+i)),2))*sm(intro,.35,1));
 br.draw(B,{ry:-.62+mx*.5+Math.sin(t*.17)*.16,rx:.2+my*.22,s,cx,cy},{net,pat:1,t,fade:1});
},9);br.onready=()=>{el.classList.add('ready');poke()};

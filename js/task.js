import{$,View,whileSeen,progress,stepper,rng,C,TAU,sm,mix,cl,rgba,hot,text,still}from'./core.js';import{Brain,mat}from'./brain.js';
const el=$('.task'),A=new View($('.back',el)),F=new View($('.front',el)),cv=$('.brain',el),B=new View(cv,true),br=new Brain(cv),pos=progress(el,3),step=stepper(el);
const P=(await fetch('data/parcels.json').then(r=>r.json())).filter(p=>p[1]>0),r=rng(5);
const base={ry:-.95,rx:.2},len=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2]),q=p=>p.slice(2,5),nn=p=>p.slice(5,8);
// the two regions: same network, both facing us, far apart
const D0=mat(1,1,{...base,s:1,cx:0,cy:0});let R1,R2,best=0;{const f=P.filter(p=>D0.dir(nn(p))[2]>.45&&D0.pr(q(p))[2]>.25);for(const a of f)for(const b of f)if(a[1]===b[1]&&a[1]===6){const d=len(q(a),q(b))*(D0.dir(nn(a))[2]+D0.dir(nn(b))[2]);if(d>best){best=d;R1=a;R2=b}}}
const L=[];{const S=P.filter(()=>r()<.17);for(let i=0;i<S.length;i++)for(let j=i+1;j<S.length;j++){const same=S[i][1]===S[j][1],d=len(q(S[i]),q(S[j]));if(d>.28&&d<1.5&&r()<(same?.25:.006))L.push({a:q(S[i]),b:q(S[j]),k:r(),n:S[i][1],w:same?1:.55})}}
const arc=(a,b,u)=>{const p=[0,1,2].map(i=>mix(a[i],b[i],u)),l=Math.hypot(...p)||1,R=mix(Math.hypot(...a),Math.hypot(...b),u)*(1+Math.sin(Math.PI*u)*(.06+.11*len(a,b)));return p.map(v=>v/l*R)}; // bends over the cortex
// 26 scalp electrodes on an ellipsoid, in rings as in the 10-20 layout
const E=[];for(const[n,ph,of]of[[1,0,0],[6,.52,0],[9,1.0,.35],[10,1.42,0]])for(let i=0;i<n;i++){const a=TAU*i/n+of;E.push([Math.sin(ph)*Math.sin(a)*1.06,Math.cos(ph)*1.0+.02,-Math.sin(ph)*Math.cos(a)*1.28])}
const wave=(t,k)=>.62*Math.sin(t*.9+k)+.3*Math.sin(t*1.57+1.3+k*2)+.22*Math.sin(t*2.3+.4+k*3),shared=t=>wave(t,0);
const tr=(k,t)=>Math.sin(t*9+k*2.1)*.5*(.6+.4*Math.sin(t*1.3+k))+Math.sin(t*23+k*5)*.28+Math.sin(t*41+k*3)*.18;
whileSeen(el,t=>{if(!A.fit()||!F.fit())return;B.fit();const p=pos(),{W,H}=A,nar=W<=1100&&H>=W,x=A.x,y=F.x;step(Math.min(2,Math.floor(p+.1)));
 const T0=nar?$('.text',el).offsetTop:0,all=sm(p,.78,1.35),eeg=sm(p,1.8,2.35),s=nar?Math.min(W*.39,T0*.31):Math.min(W*.2,H*.315),v={ry:base.ry+(still?0:Math.sin(t*.2)*.1)+all*.28+eeg*.2,rx:base.rx+eeg*.1,s,cx:nar?W*.5:W*.7,cy:nar?T0*.43:H*(.43+.04*all)};
 const k=mat(W,H,v),s1=shared(t),e1=cl(.5+.5*s1),on=sm(still?9:t-(el.t0??=t),.2,1.6);
 // bore of the scanner: rings round the head, back half behind the cortex, front half before it
 for(let i=0;i<15;i++){const yy=(i-7)*.12,lift=eeg*2.6,al=(.05+.6*Math.exp(-(((i-7-8.5*Math.sin(t*.8))/1.1)**2)))*(1-eeg)*on*all;if(al<.01)continue;for(const[g,fr]of[[x,0],[y,1]]){g.strokeStyle=rgba(C.ink,fr?al*.62:al*.5);g.lineWidth=1;g.beginPath();let pen=false;for(let j=0;j<=72;j++){const a=TAU*j/72,c=k.pr([Math.cos(a)*1.5,yy+lift,Math.sin(a)*1.5]);if((c[2]>=0)===!!fr){pen?g.lineTo(c[0],c[1]):g.moveTo(c[0],c[1]);pen=true}else pen=false}g.stroke()}}
 const pulse=.34+.66*e1;br.draw(B,v,{net:[1,2,3,4,5,6].map(i=>all*(1-eeg*.75)*(.14+.3*Math.pow(cl(.5+.5*wave(t*.8,i*1.7)),1.5))),spots:[{p:q(R1),r:.34,a:pulse*(1-all*.55)*(1-eeg)},{p:q(R2),r:.34,a:pulse*(1-all*.55)*(1-eeg)}],base:mix(1,.62,eeg),t});
 const curve=(a,b,col,al,w,dash,u1=1)=>{const m=k.pr(arc(a,b,.5)),g=m[2]>.1?y:x;g.strokeStyle=col;g.globalAlpha=al*(m[2]>.1?1:.5);g.lineWidth=w;g.setLineDash(dash||[]);g.beginPath();for(let i=0;i<=26*u1;i++){const c=k.pr(arc(a,b,i/26));g.lineTo(c[0],c[1])}g.stroke();g.setLineDash([]);g.globalAlpha=1};
 for(const l of L){const a=sm(all,l.k*.75,l.k*.75+.25);if(a>.01){const tw=.5+.5*Math.sin(t*1.1+l.k*20);curve(l.a,l.b,eeg>.5?C.eeg:hot(.44+.095*(l.n-1)),a*l.w*mix(.5+.5*tw,.2,eeg),mix(1.7,1,eeg),null,a)}}
 // the first link, as strong as the two signals are alike
 const la=on*(1-eeg);if(la>.01){y.save();y.shadowColor=C.r1;y.shadowBlur=18;curve(q(R1),q(R2),C.r2,la*mix(1,.5,all),3.2);y.restore();for(const[n,R,c]of[['Region i',R1,C.r1],['Region j',R2,C.r2]]){const o=k.pr(q(R));y.globalAlpha=la*(1-all);y.fillStyle=c;y.beginPath();y.arc(o[0],o[1],5,0,7);y.fill();y.globalAlpha=1;const up=R===R1?-1:1,sz=nar?13:16;y.save();y.shadowColor='#000';y.shadowBlur=8;for(let z=0;z<2;z++)text(y,n,o[0],o[1]+(up<0?-16:sz+14),{c,al:la*(1-all),sz,w:560,an:'center'});y.restore()}}
 // their signals
 const cw=nar?W-2*20:Math.min(W*.44,s*2.9),x0=v.cx-cw/2,y0=nar?T0*.88:H*.885,am=nar?13:H*.034,sa=on*(1-all);if(sa>.01)for(const[c,o]of[[C.r1,0],[C.r2,1]]){y.strokeStyle=c;y.lineWidth=2.4;y.globalAlpha=sa;y.beginPath();for(let i=0;i<=160;i++){const u=i/160,tt=t-(1-u)*9;y.lineTo(x0+u*cw,y0-(shared(tt)+(o?.17*Math.sin(tt*3.1):.17*Math.sin(tt*2.7+2)))*am-(o?am*.5:-am*.5))}y.stroke();const tt=t;y.fillStyle=c;y.beginPath();y.arc(x0+cw,y0-(shared(tt)+(o?.17*Math.sin(tt*3.1):.17*Math.sin(tt*2.7+2)))*am-(o?am*.5:-am*.5),4.5,0,7);y.fill();y.globalAlpha=1}
 // scalp: the circles the electrodes sit on, and two lines over the head
 if(eeg>.01){const el3=(ph,a)=>[Math.sin(ph)*Math.sin(a)*1.06,Math.cos(ph)+.02,-Math.sin(ph)*Math.cos(a)*1.28],ring=f=>{for(const[g,fr]of[[x,0],[y,1]]){g.strokeStyle=C.eeg;g.globalAlpha=eeg*(fr?.34:.14);g.lineWidth=1;g.beginPath();let pen=false;for(let j=0;j<=90;j++){const c=k.pr(f(j/90));if((c[2]>=-.15)===!!fr){pen?g.lineTo(c[0],c[1]):g.moveTo(c[0],c[1]);pen=true}else pen=false}g.stroke();g.globalAlpha=1}};for(const ph of[.52,1.0,1.42])ring(u=>el3(ph,u*TAU));ring(u=>el3(mix(-1.42,1.42,u),0));ring(u=>el3(mix(-1.42,1.42,u),Math.PI/2))}
 // electrodes, each with its trace
 if(eeg>.01)E.forEach((e,i)=>{const a=sm(eeg,.25+i*.018,.5+i*.018);if(a<=0)return;const c=k.pr(e),fr=c[2]>-.15,g=fr?y:x;g.globalAlpha=a*(fr?1:.4);g.fillStyle=C.bg;g.strokeStyle=C.eeg;g.lineWidth=1.6;g.beginPath();g.arc(c[0],c[1],nar?4.5:7,0,7);g.fill();g.stroke();g.fillStyle=C.eeg;g.globalAlpha*=.35+.65*Math.abs(tr(i,t));g.beginPath();g.arc(c[0],c[1],nar?2:3.2,0,7);g.fill();g.globalAlpha=1});
 if(eeg>.01){const n=nar?5:9;for(let j=0;j<n;j++){const yy=y0-(n-1-j)*(nar?10:0)+(nar?20:0);if(nar||j<3){const yb=nar?yy:y0+(j-1)*H*.038;y.strokeStyle=C.eeg;y.lineWidth=1.2;y.globalAlpha=eeg*.8;y.beginPath();for(let i=0;i<=260;i++){const u=i/260;y.lineTo(x0+u*cw*eeg,yb-tr(j*3,t-(1-u)*5)*(nar?4:H*.013))}y.stroke();y.globalAlpha=1}}}
},6);
br.onready=()=>dispatchEvent(new Event('resize'));


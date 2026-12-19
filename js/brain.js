// The cortex, drawn live as dots: one per vertex of the surface, over a dark body. A quiet region has small dim dots,
// an active one larger dots in the warm ramp, so a region is highlighted by the dots it owns.
let data;const load=()=>data??=fetch('data/brain.bin').then(r=>r.arrayBuffer()).then(b=>{const[n,m]=new Uint32Array(b,0,2);let o=8;const pos=new Int16Array(b,o,n*3);o+=n*6;o+=(4-o%4)%4;const nor=new Uint8Array(b,o,n*4);o+=n*4;const net=new Uint8Array(b,o,n*8);o+=n*8;const par=new Uint8Array(b,o,n*8);o+=n*8;const idx=new Uint32Array(b,o,m*3);
 let sp=0,c=0;for(let t=0;t<m;t+=16){const i=idx[t*3]*3,j=idx[t*3+1]*3;sp+=Math.hypot(pos[i]-pos[j],pos[i+1]-pos[j+1],pos[i+2]-pos[j+2])/20000;c++} // mean distance between neighbouring dots, in units of the drawing
 return{n,m,pos,nor,net,par,idx,sp:sp/c}});
const VS=`#version 300 es
precision highp float;precision highp int;
layout(location=0)in vec3 p;layout(location=1)in vec4 nr;layout(location=2)in vec4 na;layout(location=3)in vec4 nb;layout(location=4)in uvec3 pl;layout(location=5)in vec2 pb;
uniform mat4 M;uniform mat3 R;uniform float net[6];uniform vec4 spot[2];uniform float spA[2];uniform vec3 lv;uniform float parA;uniform sampler2D act;uniform float pat,tt,fade,base,rimA,ps,dots;
out vec4 col;
float ac(uint i){return texelFetch(act,ivec2(int(i),0),0).r;}
vec3 hot(float t){t=clamp(t,0.,1.);vec3 c=mix(vec3(.022,.011,.008),vec3(.36,.16,.09),smoothstep(0.,.3,t));c=mix(c,vec3(.91,.584,.416),smoothstep(.22,.58,t));c=mix(c,vec3(.96,.80,.69),smoothstep(.55,.8,t));return mix(c,vec3(.98,.94,.90),smoothstep(.78,1.,t));}
void main(){vec3 P=p*32767./20000.;vec3 n=normalize(R*nr.xyz);gl_Position=M*vec4(P,1.);col=vec4(0.);gl_PointSize=1.;if(dots<.5)return;
 if(n.z<=0.){gl_Position=vec4(2.,2.,2.,1.);return;} // dots that face away are not drawn
 float a=na.x*net[0]+na.y*net[1]+na.z*net[2]+na.w*net[3]+nb.x*net[4]+nb.y*net[5];
 a*=mix(1.,.62+.38*sin(P.x*7.+tt*.9+sin(P.y*6.-tt*.6)*1.4)*cos(P.z*5.-tt*.5),pat);
 for(int i=0;i<2;i++){float d=distance(P,spot[i].xyz)/spot[i].w;a+=spA[i]*smoothstep(1.,.35,d);}
 float pa=ac(pl.x)*lv.x+ac(pl.y)*lv.y+ac(pl.z)*lv.z,bd=mix(1.,nb.z*lv.x+nb.w*lv.y+pb.x*lv.z,parA);a=mix(a,pa,parA);
 float A=pow(clamp(nr.w*1.05,0.,1.),1.5),k=max(dot(n,normalize(vec3(-.5,.7,.6))),0.),f=n.z,rim=pow(1.-f,2.2);
 float e=clamp(a,0.,1.15),lit=(k*.75+f*.22+.10)*mix(.25,1.,A),m=smoothstep(.05,.42,e),edge=mix(.3,1.,smoothstep(.02,.14,bd));
 vec3 c=mix(vec3(.60,.70,.72)*(.34+lit*.9)*base+vec3(.24,.91,.63)*rim*.07*rimA,hot(.30+.72*e)*(.64+.6*lit),m);
 float al=mix(.2+.5*smoothstep(.05,.75,lit),.82+.18*lit,m)*smoothstep(0.,.2,f)*edge*fade;
 col=vec4(c,al);gl_PointSize=max(1.,ps*5.2/gl_Position.w*mix(.44,.92,m)*mix(.7,1.,edge));}`;
const FS=`#version 300 es
precision highp float;in vec4 col;out vec4 o;uniform float dots,fade;
void main(){if(dots<.5){o=vec4(.043,.051,.063,1.)*fade;return;} // the body, in the colour of the page: what is behind the cortex stays behind it
 vec2 q=gl_PointCoord*2.-1.;o=vec4(col.rgb,1.)*col.a*(1.-smoothstep(.5,1.,dot(q,q)));}`;
export const mat=(W,H,v)=>{ // v: ry rx s cx cy (pixels of a unit, centre in pixels)
 const{ry,rx,s,cx,cy}=v,a=Math.cos(ry),b=Math.sin(ry),c=Math.cos(rx),d=Math.sin(rx),D=5.2;
 const R=[a,0,b, d*b,c,-d*a, -c*b,d,c*a]; // rows
 const pr=p=>{const X=R[0]*p[0]+R[1]*p[1]+R[2]*p[2],Y=R[3]*p[0]+R[4]*p[1]+R[5]*p[2],Z=R[6]*p[0]+R[7]*p[1]+R[8]*p[2],w=D/(D-Z);return[cx+X*s*w,cy-Y*s*w,Z]};
 const dir=n=>[R[0]*n[0]+R[1]*n[1]+R[2]*n[2],R[3]*n[0]+R[4]*n[1]+R[5]*n[2],R[6]*n[0]+R[7]*n[1]+R[8]*n[2]];
 const sx=2*s/W,sy=2*s/H,ox=2*cx/W-1,oy=1-2*cy/H; // clip = (X*sx*D + ox*(D-Z), Y*sy*D + oy*(D-Z), z, D-Z)
 const M=new Float32Array(16);for(let j=0;j<3;j++){const X=R[j],Y=R[3+j],Z=R[6+j];M[j*4]=X*sx*D-ox*Z;M[j*4+1]=Y*sy*D-oy*Z;M[j*4+2]=-Z*1.6;M[j*4+3]=-Z}M[12]=ox*D;M[13]=oy*D;M[14]=0;M[15]=D;
 return{M,R3:new Float32Array([R[0],R[3],R[6],R[1],R[4],R[7],R[2],R[5],R[8]]),pr,dir}};
export class Brain{
 constructor(cv){this.cv=cv;this.ready=false;const g=this.g=cv.getContext('webgl2',{antialias:true,alpha:true,premultipliedAlpha:true});if(!g)return;this.init()}
 async init(){const g=this.g,d=await load();const sh=(t,s)=>{const o=g.createShader(t);g.shaderSource(o,s);g.compileShader(o);if(!g.getShaderParameter(o,g.COMPILE_STATUS))throw Error(g.getShaderInfoLog(o));return o};
  const p=this.p=g.createProgram();g.attachShader(p,sh(g.VERTEX_SHADER,VS));g.attachShader(p,sh(g.FRAGMENT_SHADER,FS));g.linkProgram(p);if(!g.getProgramParameter(p,g.LINK_STATUS))throw Error(g.getProgramInfoLog(p));g.useProgram(p);
  const buf=(a,t=g.ARRAY_BUFFER)=>{const b=g.createBuffer();g.bindBuffer(t,b);g.bufferData(t,a,g.STATIC_DRAW)};const at=(i,n,t,nz,st,of)=>{g.enableVertexAttribArray(i);g.vertexAttribPointer(i,n,t,nz,st,of)};
  buf(d.pos);at(0,3,g.SHORT,true,6,0);const nr=new Float32Array(d.n*4);const s8=new Int8Array(d.nor.buffer,d.nor.byteOffset,d.n*4);for(let i=0;i<d.n;i++){for(let k=0;k<3;k++)nr[i*4+k]=s8[i*4+k]/127;nr[i*4+3]=d.nor[i*4+3]/255}buf(nr);at(1,4,g.FLOAT,false,16,0);
  buf(d.net);at(2,4,g.UNSIGNED_BYTE,true,8,0);at(3,4,g.UNSIGNED_BYTE,true,8,4);buf(d.par);g.enableVertexAttribArray(4);g.vertexAttribIPointer(4,3,g.UNSIGNED_SHORT,8,0);at(5,2,g.UNSIGNED_BYTE,true,8,6);buf(d.idx,g.ELEMENT_ARRAY_BUFFER);this.m=d.m;this.n=d.n;this.sp=d.sp;
  this.tex=g.createTexture();g.bindTexture(g.TEXTURE_2D,this.tex);for(const k of[g.TEXTURE_MIN_FILTER,g.TEXTURE_MAG_FILTER])g.texParameteri(g.TEXTURE_2D,k,g.NEAREST);g.pixelStorei(g.UNPACK_ALIGNMENT,1);this.act=new Uint8Array(512);
  this.u=n=>this['_'+n]??=g.getUniformLocation(p,n);g.enable(g.DEPTH_TEST);g.enable(g.CULL_FACE);g.blendFunc(g.ONE,g.ONE_MINUS_SRC_ALPHA);g.polygonOffset(4,4);this.ready=true;this.onready&&this.onready()}
 draw(V,v,o={}){if(!this.ready)return null;const g=this.g,u=this.u,k=mat(V.W,V.H,v);g.viewport(0,0,this.cv.width,this.cv.height);g.clearColor(0,0,0,0);g.depthMask(true);g.clear(g.COLOR_BUFFER_BIT|g.DEPTH_BUFFER_BIT);const fade=o.fade??1;if(fade<=.004)return k;
  g.uniformMatrix4fv(u('M'),false,k.M);g.uniformMatrix3fv(u('R'),false,k.R3);g.uniform1fv(u('net'),o.net||[0,0,0,0,0,0]);const s=o.spots||[];g.uniform4fv(u('spot'),[0,1].flatMap(i=>s[i]?[...s[i].p,s[i].r]:[0,0,0,1]));g.uniform1fv(u('spA'),[0,1].map(i=>s[i]?s[i].a:0));
  g.uniform3fv(u('lv'),o.lv||[1,0,0]);g.uniform1f(u('parA'),o.par||0);g.uniform1f(u('pat'),o.pat||0);g.uniform1f(u('tt'),o.t||0);g.uniform1f(u('fade'),fade);g.uniform1f(u('base'),o.base??1);g.uniform1f(u('rimA'),o.rim??1);
  g.texImage2D(g.TEXTURE_2D,0,g.R8,512,1,0,g.RED,g.UNSIGNED_BYTE,this.act);// first the surface as a dark body: folds and the far hemisphere hide the dots behind them
  g.uniform1f(u('dots'),0);g.disable(g.BLEND);g.enable(g.POLYGON_OFFSET_FILL);g.drawElements(g.TRIANGLES,this.m*3,g.UNSIGNED_INT,0);
  // then the dots. Small on screen, every fourth one: the first 10,242 vertices of each half are an even, coarser set of the same surface
  const few=this.sp*v.s<3.2,h=this.n/2;g.uniform1f(u('dots'),1);g.uniform1f(u('ps'),this.sp*v.s*(few?2:1)*(V.d||1));g.disable(g.POLYGON_OFFSET_FILL);g.depthMask(false);g.enable(g.BLEND);
  if(few){g.drawArrays(g.POINTS,0,10242);g.drawArrays(g.POINTS,h,10242)}else g.drawArrays(g.POINTS,0,this.n);return k}}

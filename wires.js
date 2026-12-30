// A small neural network draws the name. Cutting wires zeroes weights; the rest retrain live.
// Trains the network. Runs in a worker so the page never stutters.
function brain(data,aspect){
  const N=32,B=128,shape=[[2,N],[N,N],[N,N],[N,1]],GH=48,GW=Math.round(GH*aspect),G=GW*GH;
  const zeros=()=>data.map(a=>new Float32Array(a.length)),sizes=[2,N,N,N,1];
  let P,M,V,E,mask,step,since,quiet,growing=false;
  const reset=()=>{P=data.map(a=>Float32Array.from(a));E=data.map(a=>Float32Array.from(a));M=zeros();V=zeros();mask=[0,2,4,6].map(i=>new Uint8Array(data[i].length).fill(1));step=0;since=0;quiet=true;growing=false};reset();
  const act=sizes.map(n=>new Float32Array(B*n)),pre=sizes.map(n=>new Float32Array(B*n)),D=sizes.map(n=>new Float32Array(B*n)),grad=zeros();
  const place=(s,i)=>{act[0][s*2]=(i%GW+.5)/GW*2-1;act[0][s*2+1]=((i/GW|0)+.5)/GH*2-1};
  function forward(P,n){for(let L=0;L<4;L++){const [I,O]=shape[L],w=P[L*2],b=P[L*2+1],x=act[L],y=act[L+1],z=pre[L+1];
    for(let s=0;s<n;s++){const so=s*O;for(let o=0;o<O;o++)z[so+o]=b[o];for(let i=0;i<I;i++){const a=x[s*I+i],io=i*O;for(let o=0;o<O;o++)z[so+o]+=a*w[io+o]}
      if(L<3)for(let o=0;o<O;o++)y[so+o]=Math.sin(z[so+o]);else y[s]=z[s]}}}
  // the lesson is the original network's own output
  const teach=new Float32Array(G),edge=[];
  for(let i=0;i<G;i+=B){const n=Math.min(B,G-i);for(let s=0;s<n;s++)place(s,i+s);forward(P,n);for(let s=0;s<n;s++){const t=teach[i+s]=Math.max(-1,Math.min(1,act[4][s]));if(Math.abs(t)<.93)edge.push(i+s)}}
  const ids=new Int32Array(B);
  function learn(){for(let s=0;s<B;s++){const i=ids[s]=s%2?edge[Math.random()*edge.length|0]:Math.random()*G|0;place(s,i)}
    forward(P,B);for(let s=0;s<B;s++)D[4][s]=2*(act[4][s]-teach[ids[s]])/B;
    step++;since++;const c1=1-.9**step,c2=1-.999**step,lr=.0005+.0045*Math.exp(-since/900);
    for(let L=3;L>=0;L--){const [I,O]=shape[L],w=P[L*2],gw=grad[L*2].fill(0),gb=grad[L*2+1].fill(0),x=act[L],d=D[L+1],e=D[L];
      for(let s=0;s<B;s++){const so=s*O;for(let o=0;o<O;o++)gb[o]+=d[so+o];for(let i=0;i<I;i++){const a=x[s*I+i],io=i*O;let sum=0;for(let o=0;o<O;o++){const g=d[so+o];gw[io+o]+=a*g;sum+=g*w[io+o]}if(L)e[s*I+i]=sum*Math.cos(pre[L][s*I+i])}}}
    for(let k=0;k<8;k++){const p=P[k],g=grad[k],m=M[k],v=V[k],K=k%2?null:mask[k/2],e=E[k];for(let i=0;i<p.length;i++){if(!K||K[i]){m[i]=.9*m[i]+.1*g[i];v[i]=.999*v[i]+.001*g[i]*g[i];p[i]-=lr*m[i]/c1/(Math.sqrt(v[i]/c2)+1e-6)}if(growing)p[i]+=(data[k][i]-p[i])*.01;e[i]+=(p[i]-e[i])*.03}}}
  // letter overlap: shared letter area / total letter area. Blank background earns nothing.
  function score(){let both=0,any=0;for(let i=0;i<G;i+=B*7){const n=Math.min(B,Math.ceil((G-i)/7));for(let s=0;s<n;s++)place(s,i+s*7);forward(E,n);for(let s=0;s<n;s++){const a=act[4][s]>0,b=teach[i+s*7]>0;both+=a&&b;any+=a||b}}return any?both/any:0}
  const count=()=>mask.reduce((n,m)=>n+m.reduce((a,b)=>a+b,0),0);
  function cut(list){for(const [L,k] of list){mask[L][k]=0;P[L*2][k]=E[L*2][k]=M[L*2][k]=V[L*2][k]=0}since=0;growing=false;quiet=false}
  function grow(n){const dead=[];mask.forEach((m,L)=>m.forEach((v,k)=>v||dead.push([L,k])));for(;n>0&&dead.length;n--){const [[L,k]]=dead.splice(Math.random()*dead.length|0,1);mask[L][k]=1;P[L*2][k]=data[L*2][k]}}
  // one unit of work: relearn, and if the letters still can't recover, grow wires back until they do
  let last=1;
  function work(){for(let i=0;i<20;i++)learn();last=score();
    growing=since>=900&&last<.9&&count()<mask.reduce((n,m)=>n+m.length,0)||growing&&last<.93;
    if(growing)grow(40);
    if(!growing&&(since>5000||since>1500&&last>.975))quiet=true;
    return last}
  return {work,cut,reset,count,score,get mask(){return mask},get weights(){return E},get quiet(){return quiet},get growing(){return growing}};
}
{
const $=i=>document.getElementById(i),data=NAME_NET.p,N=32,shape=[[2,N],[N,N],[N,N],[N,1]],copy=()=>data.map(a=>Float32Array.from(a));
// size a canvas to its box; returns css size and scale
function fit(c,cap=2){const r=c.getBoundingClientRect(),d=Math.min(devicePixelRatio||1,cap),w=Math.round(r.width*d),h=Math.round(r.height*d);
  const changed=c.width!==w||c.height!==h; if(changed){c.width=w;c.height=h} return {w:r.width,h:r.height,d,changed}}
function program(gl,frag){const p=gl.createProgram();
  for(const [t,s] of [[gl.VERTEX_SHADER,'#version 300 es\nvoid main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(p*2.-1.,0,1);}'],[gl.FRAGMENT_SHADER,'#version 300 es\nprecision highp float;precision highp sampler2D;\n'+frag]]){
    const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);if(!gl.getShaderParameter(o,gl.COMPILE_STATUS))console.error(gl.getShaderInfoLog(o));gl.attachShader(p,o)}
  gl.linkProgram(p);gl.useProgram(p);return n=>gl.getUniformLocation(p,n)}
function texture(gl,filter){gl.bindTexture(gl.TEXTURE_2D,gl.createTexture());for(const k of ['TEXTURE_MIN_FILTER','TEXTURE_MAG_FILTER'])gl.texParameteri(gl.TEXTURE_2D,gl[k],filter);for(const k of ['TEXTURE_WRAP_S','TEXTURE_WRAP_T'])gl.texParameteri(gl.TEXTURE_2D,gl[k],gl.CLAMP_TO_EDGE)}


const gl=$('name').getContext('webgl2'),cx=$('net').getContext('2d'),full=()=>[0,2,4,6].map(i=>new Uint8Array(data[i].length).fill(1));
// 'show' is what is on screen; it glides toward 'goal', the newest weights from the worker
let show=copy(),goal=copy(),mask=full(),U,ghosts=[],dirty=true,last=null,version=0,moving=false,intact=1,growing=false;
const total=mask.reduce((n,m)=>n+m.length,0);
if(gl){ // every weight matrix lives in one float texture: rows are output nodes, 8 texels hold 32 inputs
U=program(gl,`uniform sampler2D W;uniform vec2 R;out vec4 o;
void main(){vec2 p=vec2(gl_FragCoord.x/R.x,1.-gl_FragCoord.y/R.y)*2.-1.;vec4 a[8],b[8];
for(int j=0;j<32;j++){vec4 w=texelFetch(W,ivec2(0,j),0);a[j>>2][j&3]=sin(w.x*p.x+w.y*p.y+w.z);}
for(int L=0;L<2;L++){int c=1+L*9;for(int j=0;j<32;j++){float s=texelFetch(W,ivec2(c+8,j),0).x;for(int i=0;i<8;i++)s+=dot(a[i],texelFetch(W,ivec2(c+i,j),0));b[j>>2][j&3]=sin(s);}for(int i=0;i<8;i++)a[i]=b[i];}
float y=texelFetch(W,ivec2(27,0),0).x;for(int i=0;i<8;i++)y+=dot(a[i],texelFetch(W,ivec2(19+i,0),0));
float e=max(fwidth(y)*.75,.02),k=smoothstep(-e,e,y);vec2 q=abs(p);k*=smoothstep(1.,.97,q.x)*smoothstep(1.,.92,q.y);o=vec4(vec3(.945,.953,.965)*k,k);}`);texture(gl,gl.NEAREST)}
const tx=new Float32Array(28*N*4);
function upload(){const at=(c,j,k,v)=>tx[(j*28+c)*4+k]=v;for(let j=0;j<N;j++){at(0,j,0,show[0][j]);at(0,j,1,show[0][N+j]);at(0,j,2,show[1][j]);for(let L=0;L<2;L++){for(let i=0;i<N;i++)at(1+L*9+(i>>2),j,i&3,show[2+L*2][i*N+j]);at(9+L*9,j,0,show[3+L*2][j])}at(19+(j>>2),0,j&3,show[6][j])}at(27,0,0,show[7][0]);
  gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA32F,28,N,0,gl.RGBA,gl.FLOAT,tx)}
let geo={w:1,h:1};
// signal runs upward: inputs at the bottom, output at the top, just under the name
const ROW=[0,.17,.5,.83,1];
const node=(l,i)=>{const {w,h}=geo,y=h-9-(h-18)*ROW[l],W=w-8;return l===0?[w/2+(i-.5)*W*.3,y]:l===4?[w/2,y]:[w/2+((i+.5)/N-.5)*W,y]};
// a wire leaves and arrives vertically, like a thread; t runs from one end to the other
const along=(A,E,t)=>{const u=t*t*(3-2*t);return [A[0]+(E[0]-A[0])*u,A[1]+(E[1]-A[1])*(1.5*t*(1-t)*(1-t)+1.5*t*t*(1-t)+t*t*t)]};
const thread=(p,A,E)=>{const m=(A[1]+E[1])/2;p.moveTo(A[0],A[1]);p.bezierCurveTo(A[0],m,E[0],m,E[0],E[1])};

const host=()=>{const b=brain(DATA,ASPECT);let v=0,on=false;
  const run=()=>{if(b.quiet){on=false;return}const s=b.work();postMessage({v,w:b.weights,mask:b.mask,s,g:b.growing,q:b.quiet});setTimeout(run)};
  onmessage=e=>{v=e.data.v;if(e.data.cut)b.cut(e.data.cut);else b.reset();if(!on&&!b.quiet){on=true;setTimeout(run)}}};
const worker=new Worker(URL.createObjectURL(new Blob([brain.toString()+';('+host.toString().replace('DATA',JSON.stringify(data)).replace('ASPECT',NAME_NET.aspect)+')()'],{type:'text/javascript'})));
worker.onmessage=({data:m})=>{if(m.v!==version)return;goal=m.w;mask=m.mask;intact=m.s;growing=m.g;moving=true;say(m.q)};
let queue=[];
const cutEdge=(L,k)=>{mask[L][k]=0;goal[L*2][k]=0;const O=shape[L][1];ghosts.push([node(L,k/O|0),node(L+1,k%O),1]);queue.push([L,k]);moving=true};
const send=()=>{if(queue.length){worker.postMessage({v:++version,cut:queue});queue=[]}};
function slice(a,b){const side=(p,q,r)=>(q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0]);
  for(let L=0;L<4;L++){const O=shape[L][1];for(let k=0;k<mask[L].length;k++)if(mask[L][k]){const A=node(L,k/O|0),E=node(L+1,k%O);
    if(Math.max(a[1],b[1])<E[1]||Math.min(a[1],b[1])>A[1]||Math.max(a[0],b[0])<Math.min(A[0],E[0])||Math.min(a[0],b[0])>Math.max(A[0],E[0]))continue;
    for(let i=0,c=A;i<8;i++){const d=along(A,E,(i+1)/8);if(side(a,b,c)*side(a,b,d)<=0&&side(c,d,a)*side(c,d,b)<=0){cutEdge(L,k);break}c=d}}}}
const el=$('net'),pos=e=>{const r=el.getBoundingClientRect();return [e.clientX-r.left,e.clientY-r.top]};
addEventListener('pointerdown',e=>{const p=pos(e);last=p[0]>-60&&p[0]<geo.w+60&&p[1]>-20&&p[1]<geo.h+20?p:null;if(last&&e.target===el)e.preventDefault()});addEventListener('pointerup',()=>last=null);addEventListener('pointercancel',()=>last=null);
addEventListener('pointermove',e=>{if(!last)return;const p=pos(e);slice(last,p);send();last=p});
// real pruning: the weakest wires go first
$('half').onclick=()=>{const live=[];for(const L of [1,2])mask[L].forEach((v,k)=>v&&live.push([L,k,Math.abs(goal[L*2][k])]));live.sort((a,b)=>a[2]-b[2]).slice(0,live.length/2|0).forEach(([L,k])=>cutEdge(L,k));send()};
$('restore').onclick=()=>{queue=[];worker.postMessage({v:++version});goal=copy();mask=full();ghosts=[];intact=1;growing=false;moving=true;say(true)};
function say(done){const n=mask.reduce((s,m)=>s+m.reduce((x,y)=>x+y,0),0);
  $('left').textContent=n.toLocaleString()+' of '+total.toLocaleString()+' wires'+(n<total||!done?', name '+Math.round(intact*100)+'% intact'+(growing?', growing wires back':done?'':', relearning'):'')}
say(true);
function frame(dt){
  const c=$('name'),a=fit(el,3),g=fit(c,3);geo={w:a.w,h:a.h};
  if(moving){const f=1-Math.exp(-dt*9);let far=0;for(let k=0;k<8;k++){const s=show[k],t=goal[k];for(let i=0;i<s.length;i++){const d=t[i]-s[i];s[i]+=d*f;far=Math.max(far,Math.abs(d))}}if(far<1e-4)moving=false;dirty=true}
  if(gl&&(dirty||g.changed)){upload();gl.viewport(0,0,c.width,c.height);gl.uniform2f(U('R'),c.width,c.height);gl.clear(gl.COLOR_BUFFER_BIT);gl.drawArrays(gl.TRIANGLES,0,3)}
  watch(dt);draw(a,dt);dirty=false}

// The network is always answering one question: is this spot inside a letter? The spot drifts across
// the name, or follows the pointer, and each neuron and wire is lit by what it is really doing there.
const calm=matchMedia('(prefers-reduced-motion: reduce)').matches,spot=[-.6,0],fire=[2,N,N,N,1].map(n=>new Float32Array(n)),lit=fire.map(f=>new Float32Array(f.length));
let clock=0,hover=null,peak=[1,1,1,1];
$('name').addEventListener('pointermove',e=>{const r=e.target.getBoundingClientRect();hover=[(e.clientX-r.left)/r.width*2-1,(e.clientY-r.top)/r.height*2-1]});
$('name').addEventListener('pointerleave',()=>hover=null);
function watch(dt){if(!calm)clock+=dt;
  const to=hover||[-.93*Math.cos(clock/5),.5*Math.sin(clock/1.3)],g=1-Math.exp(-dt*(hover?20:4));for(const i of [0,1])spot[i]+=(to[i]-spot[i])*g;
  fire[0].set(spot);for(let L=0;L<4;L++){const [I,O]=shape[L],w=show[L*2],b=show[L*2+1];for(let o=0;o<O;o++){let z=b[o];for(let i=0;i<I;i++)z+=fire[L][i]*w[i*O+o];fire[L+1][o]=L<3?Math.sin(z):Math.max(-1,Math.min(1,z))}}
  const f=calm&&!hover?1:1-Math.exp(-dt*9);lit.forEach((l,n)=>{for(let i=0;i<l.length;i++)l[i]+=(fire[n][i]-l[i])*f});
  const d=$('spot').style;d.left=(spot[0]+1)*50+'%';d.top=(spot[1]+1)*50+'%'}
const web=document.createElement('canvas'),BLUE='#8ab4f8',COPPER='#f0a47e';
function draw(a,dt){
  // the resting web only changes when weights do
  if(dirty||a.changed||!web.width){web.width=el.width;web.height=el.height;const x=web.getContext('2d');x.setTransform(a.d,0,0,a.d,0,0);x.strokeStyle='#aab4c4';
    for(let L=0;L<4;L++){const O=shape[L][1],p=new Path2D();for(let k=0;k<mask[L].length;k++)if(mask[L][k])thread(p,node(L,k/O|0),node(L+1,k%O));x.globalAlpha=L%3?.045:.16;x.lineWidth=.5;x.stroke(p)}}
  cx.setTransform(1,0,0,1,0,0);cx.clearRect(0,0,el.width,el.height);cx.drawImage(web,0,0);cx.setTransform(a.d,0,0,a.d,0,0);
  for(let L=0;L<4;L++){const O=shape[L][1],w=show[L*2],bins=Array.from({length:10},()=>new Path2D());let top=1e-6;
    for(let k=0;k<w.length;k++)if(mask[L][k]){const c=lit[L][k/O|0]*w[k],m=Math.abs(c);if(m>top)top=m;const s=m/peak[L];if(s<.36)continue;thread(bins[Math.min(4,(s-.36)/.64*5|0)+(c<0?5:0)],node(L,k/O|0),node(L+1,k%O))}
    peak[L]+=(top-peak[L])*.1;
    // blue wires are pushing the next neuron up right now, copper ones are pulling it down
    bins.forEach((p,i)=>{const s=(i%5+1)/5;cx.strokeStyle=i<5?BLUE:COPPER;cx.globalAlpha=.1+s*s*.7;cx.lineWidth=.45+s*.55;cx.stroke(p)})}
  for(const G of ghosts){const [A,E]=G;G[2]-=dt*1.8;const f=.5*Math.max(0,G[2]);cx.globalAlpha=f*.22;cx.strokeStyle='#fff';cx.lineWidth=.6;cx.beginPath();for(const [P,Q] of [[A,E],[E,A]]){cx.moveTo(...P);for(let i=1;i<4;i++)cx.lineTo(...along(P,Q,f*i/3))}cx.stroke()}
  ghosts=ghosts.filter(G=>G[2]>0);  for(let l=0;l<5;l++)for(let i=0;i<lit[l].length;i++){const [x,y]=node(l,i),v=lit[l][i],m=Math.min(1,Math.abs(v)),big=l%4?1:1.7;cx.fillStyle=v<0?COPPER:BLUE;
    cx.globalAlpha=m*m*.22;cx.beginPath();cx.arc(x,y,(1.6+m*3)*big,0,7);cx.fill();
    cx.globalAlpha=1;cx.fillStyle='#202124';cx.beginPath();cx.arc(x,y,(.9+m*1)*big,0,7);cx.fill();cx.globalAlpha=.3+m*.7;cx.fillStyle=v<0?COPPER:BLUE;cx.fill()}
  cx.globalAlpha=1}
let prev=0;const loop=t=>{if(el.getBoundingClientRect().bottom>0)frame(Math.min(.04,(t-prev)/1000));prev=t;requestAnimationFrame(loop)};requestAnimationFrame(loop);
}

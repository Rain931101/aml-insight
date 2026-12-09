const story = document.querySelector('.flow-story');
const canvas = story.querySelector('canvas');
const context = canvas.getContext('2d');
const chapters = [...story.querySelectorAll('.flow-copy section')];
const links = [...story.querySelectorAll('.flow-nav a')];
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const route = [[-.72,.36],[-.4,.36],[-.4,-.26],[.16,-.26],[.16,.18],[.66,.18],[.66,-.44]];
let frame = 0;

function draw() {
  frame = 0;
  const {width,height} = canvas.getBoundingClientRect();
  if (!width || !height) return;
  const ratio = Math.min(devicePixelRatio,2);
  canvas.width = width*ratio;
  canvas.height = height*ratio;
  context.setTransform(ratio,0,0,ratio,0,0);
  const rect = story.getBoundingClientRect();
  const clamp = value => Math.max(0,Math.min(1,value));
  const progress = clamp((innerHeight*.35-rect.top)/Math.max(1,rect.height-innerHeight*.5));
  const active = Math.max(0,chapters.findLastIndex(section=>section.getBoundingClientRect().top<innerHeight*.51));
  links.forEach((link,i)=>i===active?link.setAttribute('aria-current','step'):link.removeAttribute('aria-current'));
  const depth = reduced.matches ? 0 : progress*3.2;
  const size = Math.min(width,height)*.46;
  for(let layer=5;layer>=0;layer--){
    const z=layer-depth;
    if(z<-.72) continue;
    const scale=1/(1+z*.53);
    const x=value=>width*.5+value*size*scale+(reduced.matches?0:(progress-.5)*layer*8);
    const y=value=>height*.5+value*size*scale+(reduced.matches?0:z*height*.06);
    context.globalAlpha=Math.min(1,Math.max(.08,(z+.72)*1.7))* (layer===Math.ceil(depth)?1:.35);
    context.lineWidth=1;
    context.strokeStyle='#638d7c';
    context.strokeRect(x(-.92),y(-.72),x(.92)-x(-.92),y(.72)-y(-.72));
    for(let grid=-.6;grid<=.6;grid+=.2){
      context.beginPath();context.moveTo(x(-.92),y(grid));context.lineTo(x(.92),y(grid));context.stroke();
    }
    const reveal=reduced.matches?route.length-1:progress*7.8+0.7;
    context.strokeStyle='#b9ec9c';context.lineWidth=2;
    for(let i=1;i<route.length;i++){
      const part=clamp(reveal-i+1),[ax,ay]=route[i-1],[bx,by]=route[i];
      if(!part) break;
      context.beginPath();context.moveTo(x(ax),y(ay));context.lineTo(x(ax+(bx-ax)*part),y(ay+(by-ay)*part));context.stroke();
      context.fillStyle='#e2ffc9';context.beginPath();context.arc(x(ax),y(ay),3.5*scale,0,Math.PI*2);context.fill();
    }
  }
  context.globalAlpha=1;
}
function schedule(){if(!frame) frame=requestAnimationFrame(draw);}
addEventListener('scroll',schedule,{passive:true});
new ResizeObserver(schedule).observe(canvas);
reduced.addEventListener('change',schedule);
schedule();

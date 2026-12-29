/* Studio's parameter curves stay in place. The rack shows measurements. */
(() => {
  'use strict';
  const teal='#347678',rose='#ad5865',ink='#706144';
  const clamp=v=>Math.min(1,Math.max(0,v));
  const db=v=>v<=-99?'−∞':v.toFixed(1).replace('-','−');
  function plot(card,name) {
    const canvas=document.createElement('canvas');
    canvas.className='panel-trace '+name;
    canvas.setAttribute('role','img');
    card.append(canvas);
    function box({x,y,w,h},label) {
      w=Math.floor(w);h=Math.floor(h);
      canvas.hidden=w<10||h<8;
      if(canvas.hidden)return;
      canvas.setAttribute('aria-label',label);
      Object.assign(canvas.style,{left:Math.round(x)+'px',top:Math.round(y)+'px',width:w+'px',height:h+'px'});
      if(canvas.width!==w*2||canvas.height!==h*2){canvas.width=w*2;canvas.height=h*2;}
      const c=canvas.getContext('2d');
      c.setTransform(2,0,0,2,0,0);c.clearRect(0,0,w,h);
      c.font='10px "Spline Sans Mono",monospace';
      c.lineJoin='round';c.lineCap='round';c.textBaseline='middle';
      function text(t,x,y,color=ink,align='left'){
        c.fillStyle=color;c.textAlign=align;c.fillText(t,x,y);
      }
      function grid(x,y,r,b){
        c.fillStyle='#5943200a';c.fillRect(x,y,r-x,b-y);
        c.fillStyle='#89714c32';c.fillRect(x,b-1,r-x,1);
        for(let i=0;i<=8;i++) c.fillRect(x+(r-x-1)*i/8,y,1,b-y);
      }
      function line(values,x,y,r,b,color,shade=false){
        if(!values?.length)return;
        c.beginPath();
        values.forEach((v,i)=>{
          if(v==null)return;
          const px=x+(r-x)*i/Math.max(1,values.length-1),py=b-1-(b-y-2)*clamp(v);
          if(i && values[i-1]!=null)c.lineTo(px,py);else c.moveTo(px,py);
        });
        c.strokeStyle=color;c.lineWidth=1.45;c.stroke();
        if(shade){
          c.lineTo(r,b);c.lineTo(x,b);c.closePath();c.fillStyle=color+'29';c.fill();
        }
      }
      return {c,w,h,text,grid,line};
    }
    return {box,hide:()=>{canvas.hidden=true;},get area(){
      return {x:0,y:0,w:card.clientWidth,h:card.clientHeight};
    }};
  }
  function spectrum(p,data,profile,ddsp) {
    const bars=data?.bins||profile?.bars;
    const rect=p.area;
    const label=data?'FFT':profile?.label||'Hz';
    const a=p.box(rect,label+' · '+(data?'spectrum in dBFS':'relative harmonics'));
    if(!a)return;
    const {w,h,c,text,grid}=a;
    const left=62;
    text(label,left-9,h/2-6,teal,'right');
    text(data?'dBFS':'Harm.',left-9,h/2+6,ink,'right');
    grid(left,1,w-1,h-1);
    if(!bars){text('Play to measure',left+8,h/2);return;}
    const freq=data?.hz;
    const pos=i=>left+(w-2-left)*(freq?Math.log((freq[i]||data.high)/freq[0])/Math.log(data.high/freq[0]):i/bars.length);
    c.fillStyle=teal;
    bars.forEach((v,i)=>{
      const x=pos(i),amount=(h-3)*clamp((v+72)/72);
      c.fillRect(x+.3,h-1-amount,Math.max(.7,pos(i+1)-x-1),amount);
    });
  }
  function envelope(p,data,source,profile,ddsp,app) {
    const rect=p.area;
    const raw=source?.energy;
    let values,label,info;
    if(data){
      values=data.track.map(t=>(t[0]+72)/72);
      label='RMS';info=(values.length*.02).toFixed(2)+' s';
    }else if(raw){
      const range=Math.max(2,...raw.map(Math.abs));
      values=raw.map(v=>.5+.48*v/range);label='Source';info='Energy';
    }else if(profile?.envelope){
      values=profile.envelope.map(v=>(v+72)/72);label='Capture';info='Energy';
    }else if(ddsp){
      const {soften,body,settle}=app.output;
      values=Array.from({length:121},(_,i)=>{
        const t=i/100;
        return (soften?clamp(t/(.16*soften)):1)*(1+(10**(.6*(body-1))-1)*clamp((t-.16*soften)/(.025+.95*settle)));
      });
      label='Key gain';info='1.2 s';
    }else{
      const a=p.box(rect,'Output envelope');
      if(a)a.text('Play to measure RMS',8,a.h/2);
      return;
    }
    const a=p.box(rect,label+' · '+info);
    if(!a)return;
    const {w,h,grid,text,line}=a,L=62;
    text(label,L-9,h/2-6,rose,'right');text(info,L-9,h/2+6,ink,'right');
    grid(L,1,w-1,h-1);
    line(values,L,1,w-1,h-1,rose,true);
  }
  function pitchAndEnergy(p,data,note) {
    const rect=p.area;
    rect.upper=rect.h/2-2;rect.lower=rect.h/2+2;
    const a=p.box(rect,data?'Output pitch estimate and level':'Source pitch and energy');
    if(!a)return;
    const {w,h,grid,text,line}=a;
    let pitch,energy,readout,first='Pitch',second='Energy';
    if(data){
      const anchor=data.track.filter(t=>t[1]).at(-1)?.[1]||440;
      const cents=data.track.map(t=>t[1]?1200*Math.log2(t[1]/anchor):null);
      const range=Math.max(50,...cents.map(Math.abs));
      pitch=cents.map(v=>v==null?null:.5+.46*v/range);
      energy=data.track.map(t=>(t[0]+72)/72);
      const last=data.track.at(-1)?.[1];
      readout=last?last.toFixed(1)+' Hz':'— Hz';second='RMS';
    }else if(note){
      const axis=(arr,floor)=>{const r=Math.max(floor,...arr.map(Math.abs));return arr.map(x=>.5+.44*x/r);};
      pitch=note.pitch&&axis(note.pitch,50);
      energy=note.energy&&axis(note.energy,2);
      readout='Source';
    }else{
      const notes=window.quillPiano?.getNotes()||[];
      const end=Math.max(0,...notes.map(n=>n.start+n.len));
      pitch=[];energy=[];first='Note';second='Vel';readout='Roll';
      const keys=notes.map(n=>n.midi),low=Math.min(...keys)-1,high=Math.max(...keys)+1;
      for(let i=0;i<100;i++){
        const t=i*end/100,n=notes.find(v=>v.start<=t&&t<v.start+v.len);
        pitch.push(n?(n.midi-low)/(high-low):null);energy.push(n?n.vel/127:null);
      }
    }
    const compact=w<145;
    for(const [y,b,title,arr,color,unit] of [[0,rect.upper,first,pitch,rose,readout],
         [rect.lower,h,second,energy,teal,data?db(data.rms)+' dB':'']]){
      const l=compact?0:46,r=compact?w:w-60,top=compact?y+14:y+1;
      const caption=compact&&data&&unit?unit:title;
      text(compact&&w<52?caption.replace(/\s(Hz|dB)$/,''):caption,0,compact?y+7:(y+b)/2,color);
      if(!compact)text(unit,w-1,(y+b)/2,ink,'right');
      grid(l,top,r,b-1);
      if(arr?.some(v=>v!=null))line(arr,l,top,r,b-1,color);
      else text('—',(l+r)/2,(top+b)/2,ink,'center');
    }
  }
  window.attachPanels=(stage,app,api)=>{
    const find=s=>stage.querySelector(s);
    const rack=find('#mixRack'), toggle=find('#readouts');
    const hosts=rack.querySelector('.plots').children;
    const tone=plot(hosts[0],'spectrum'),amp=plot(hosts[1],'contour'),pitch=plot(hosts[2],'motion');
    const bars=stage.querySelectorAll('.bus-meter i'), values=stage.querySelectorAll('.level-values span');
    function meter(data) {
      for(const [i,label,v] of [[0,'Peak',data?.peak??-100],[1,'RMS',data?.rms??-100]]) {
        bars[i].style.width=100*clamp((v+60)/60)+'%';
        values[i].textContent=label+' '+db(v);
      }
    }
    let key='',pair='',source=null,profile=null,last=null,until=0,alive=true,serial=0,drawn='',drawnGain='';
    function show(open) {
      rack.hidden=!open;
      toggle.setAttribute('aria-expanded', String(open));
      paint();
    }
    toggle.onclick=()=>show(rack.hidden);
    find('#closeRack').onclick=()=>show(false);
    function escape(e){
      if(!rack.hidden && e.key==='Escape'){show(false);toggle.focus();}
    }
    document.addEventListener('keydown',escape);
    function paint(){
      if(!alive)return;
      const ddsp=stage.dataset.engine==='ddsp';
      const using=last && performance.now()<until;
      const mode=using?last.origin:last?'Last':'Source';
      stage.dataset.readout=mode;
      meter(using?last:null);
      if(rack.hidden)return;
      rack.querySelector('h2').textContent=using?mode:last?'Last output':'Reference';
      spectrum(tone,last,profile,ddsp);
      envelope(amp,last,source,profile,ddsp,app);
      pitchAndEnergy(pitch,last,source);

    }

    let paused=false;
    const pending=new Set();
    function request(op){
      pending.add(op);
      op.then(()=>pending.delete(op),()=>pending.delete(op));
      return op;
    }
    app.pausePanels=async()=>{
      paused=true;
      clearTimeout(timer);
      await Promise.allSettled([...pending]);
    };
    window.quillResumePanels=()=>{
      if(paused && alive){paused=false;timer=setTimeout(tick,70);}
    };
    async function tick(){
      if(!alive||paused)return;
      try{
        if(!document.hidden && api()?.panel_levels){
          const epoch=serial;
          const data=await request(api().panel_levels(pair));
          if(!alive)return;
          if(epoch===serial && data && data.track.length){
            last=data;until=performance.now()+175;paint();
          }else if(until && performance.now()>=until){
            until=0;paint();
          }
        }
      }catch(e){if(until && performance.now()>=until){until=0;paint();}}
      if(alive&&!paused)timer=setTimeout(tick,70);
    }
    let timer=setTimeout(tick,70);
    return {
      note(row){source=row;last=null;until=0;serial++;paint();},
      sync(id,behavior,loading){
        const next=JSON.stringify([id,behavior,stage.dataset.engine]);
        if(drawn && drawnGain!==JSON.stringify(app.adsrVals) && !until) last=null;
        drawnGain=JSON.stringify(app.adsrVals);
        if(pair!==next){
          pair=next;last=null;until=0;serial++;drawn='';
        }
        if(loading){key='';profile=null;return;}
        if(!paused && key!==id && api()?.panel_reference){
          key=id;profile=null;
          request(api().panel_reference(id)).then(v=>{
            if(!alive||key!==id)return;
            profile=v;paint();
          }).catch(()=>{});
        }
        const state=JSON.stringify([pair,stage.dataset.engine,app.output,app.adsrVals,app.params,
          find('.amp .in').className,find('.vib .in').clientWidth,find('.amp .in').clientHeight,find('.vib .in').clientHeight,find('.vib .dial').hidden,
          !source && !last ? window.quillPiano?.getNotes() : null]);
        if(state!==drawn){
          drawn=state;paint();
        }
      },
      dispose(){document.removeEventListener('keydown',escape);alive=false;clearTimeout(timer);delete app.pausePanels;delete window.quillResumePanels;}
    };
  };
})();

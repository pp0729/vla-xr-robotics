"""B closed-loop page; reuse the capture page's coordinates and preview layout."""
import re
from .camera_capture import PREVIEW_HTML

STYLE=PREVIEW_HTML.split('<style>',1)[1].split('</style>',1)[0]
POSITIONS=re.search(r'<div id="position-controls">.*?</div>',PREVIEW_HTML,re.S).group(0)
HTML='''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AR5 B 闭环推理</title><style>'''+STYLE+'''
#start-model {background:#176347;font-size:17px;font-weight:bold}
#live-wrap,#replay-wrap {flex:1;min-height:0;display:flex;flex-direction:column;gap:5px}
#replay-wrap[hidden],#live-wrap[hidden] {display:none}
#service-info {font-size:12px;flex:none;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#run-result {flex:none;background:#26333f;padding:7px;overflow-wrap:anywhere;font-size:13px}
#stage-badges {display:flex;gap:12px;flex-wrap:wrap;margin:5px 0}
.pass {color:#72e6b3}.fail {color:#ff9d8e}
#players {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));flex:1;min-height:0;align-items:start;gap:4px}
#players figure {margin:0;min-height:0} #players figcaption {text-align:center;font-size:13px}
#players video {display:block;width:100%;max-height:calc(100dvh - 300px);aspect-ratio:4/3;object-fit:contain;background:black}
#replay-controls {display:flex;align-items:center;gap:10px;flex:none} #replay-seek {flex:1;width:auto}
#result-error {color:#ff9d8e} #result-detail {white-space:pre-wrap;max-height:40vh;overflow:auto;font-size:12px}
#runs {max-width:260px;padding:5px;background:#283b4a;color:white}
</style></head><body><div id="recording-status" data-phase="unknown">连接中断／状态未知</div><main>
<div id="toolbar">'''+POSITIONS+'''
<button id="start-model" disabled>开始推理</button>
<span>reset · 16×50ms</span><select id="enabled-arms"><option value="left">左臂模型／右臂保持（旧策略对照）</option><option value="both">左右完整执行</option></select>
<button id="view-live">实时预览</button><button id="view-replay">同步回放</button>
<select id="runs"><option value="">本页运行记录</option></select>
</div><div id="bottle-result">应用并复位 → 查看实际三路画面 → 开始推理</div>
<div id="service-info" title="">checkpoint 核对中</div>
<div id="result-error" role="alert"></div>
<div id="live-wrap"><div id="camera-labels"><span>左腕 · cam_left_wrist</span><span>右腕 · cam_right_wrist</span><span>固定 · cam_high</span></div>
<section id="video-stage"><img id="three" alt="实际状态三路RGB预览"></section></div>
<div id="replay-wrap" hidden><section id="run-result"><div id="result-heading">本轮结果</div><div id="stage-badges"></div><div id="result-positions"></div><div id="result-checkpoint"></div>
<details><summary>停止原因／路径／首帧与首请求证据</summary><pre id="result-detail"></pre></details></section>
<div id="players"><figure><figcaption>固定视角</figcaption><video id="replay-high" muted playsinline preload="metadata"></video></figure>
<figure><figcaption>左腕</figcaption><video id="replay-left" muted playsinline preload="metadata"></video></figure>
<figure><figcaption>右腕</figcaption><video id="replay-right" muted playsinline preload="metadata"></video></figure></div>
<div id="replay-controls"><button id="replay-play">播放三路</button><input id="replay-seek" type="range" min="0" max="1000" step="1" value="0"><span id="replay-time">0.00 / 0.00 s</span></div></div>
</main><script>
const $=id=>document.getElementById(id);
const bar=$('recording-status'),apply=$('bottle-apply'),start=$('start-model');
const inputs=[$('bottle-x'),$('bottle-y'),$('plate-x'),$('plate-y')];
const videos=[$('replay-high'),$('replay-left'),$('replay-right')];
const names=['cam_high','cam_left_wrist','cam_right_wrist'];
let latest=null,lastStatus=0,polling=false,initialized=false,runSeen=null,selectedRun=null,playing=false;
window.pageEvidence={};
function mode(replay){$('live-wrap').hidden=replay;$('replay-wrap').hidden=!replay;if(!replay)pause();}
function unknown(){bar.dataset.phase='unknown';bar.textContent='连接中断／状态未知';apply.disabled=start.disabled=true;}
function formatPose(v){return Array.isArray(v)?v.slice(0,3).map(x=>Number(x).toFixed(6)).join(', '):'未记录';}
function paint(s){
 latest=s;const p=s.phase;
 const phaseNames={loading:'加载中',preparing:'复位及稳定中',ready:'可开始推理',running:'模型闭环运行中',saving:'保存／封装回放中',finished:'本轮已结束',error:'发生错误'};
 bar.dataset.phase=p==='running'?'recording':(p==='saving'?'saving':(p==='error'?'error':'stopped'));
 bar.textContent=phaseNames[p]+' · 左腕模型输入准心：'+(s.inference_tcp_crosshair?'实验开启':'关闭')+' · '+(s.message||'')+(s.progress?' · '+s.progress.model_sim_s.toFixed(2)+' / 30 s · '+s.progress.prediction_requests+' 次预测':'');
 const busy=!['ready','finished','error'].includes(p);
 apply.disabled=busy||!s.camera_alive;start.disabled=p!=='ready'||!s.preview_ready||!s.can_start;
 inputs.forEach(i=>i.disabled=busy);$('enabled-arms').disabled=busy;
 if(!initialized&&s.enabled_arms)$('enabled-arms').value=s.enabled_arms;
 if(!initialized&&s.offsets){inputs.forEach((i,n)=>i.value=s.offsets[n]);initialized=true;}
 $('bottle-result').textContent='实际瓶 xyz (m)：'+formatPose(s.actual_bottle_pose)+' · 盘：'+formatPose(s.actual_plate_pose)+' · 仿真 '+Number(s.sim_time_s||0).toFixed(2)+' s · +X 前 / +Y 左';
 if(s.checkpoint){$('service-info').textContent='checkpoint：'+s.checkpoint.path+' · PID '+s.checkpoint.pid+' · '+s.checkpoint.source;$('service-info').title=s.checkpoint.source+' · '+s.checkpoint.verified_at;}
 $('result-error').textContent=s.error||'';
 const history=s.runs||[];const list=$('runs');
 const ids=history.map(x=>x.run).join('|');
 if(list.dataset.ids!==ids){list.replaceChildren(new Option('本页运行记录',''));history.forEach(x=>list.add(new Option(x.run,x.run)));list.dataset.ids=ids;list.value=selectedRun||'';}
 if(s.latest_result&&s.latest_result.run!==runSeen){runSeen=s.latest_result.run;showResult(s.latest_result);}
 if(p==='preparing'||p==='ready'&&s.preparation_id!==window.pageEvidence.preparation_id){mode(false);}
 window.pageEvidence.phase=p;window.pageEvidence.preparation_id=s.preparation_id;
}
async function post(route,value){const response=await fetch(route,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(value)});const v=await response.json();if(!response.ok)throw Error(v.error||'请求失败');return v;}
apply.onclick=async()=>{apply.disabled=true;try{if(inputs.some(i=>!i.value.trim()))throw Error('请填写四个偏移值');const [x,y,px,py]=inputs.map(i=>Number(i.value));if(![x,y,px,py].every(Number.isFinite))throw Error('偏移必须是有限厘米数');await post('/scene-positions',{bottle:{x_cm:x,y_cm:y},plate:{x_cm:px,y_cm:py}});mode(false);}catch(e){$('result-error').textContent=e.message;}};
start.onclick=async()=>{start.disabled=true;try{await post('/model-start',{enabled_arms:$('enabled-arms').value});mode(false);}catch(e){$('result-error').textContent=e.message;}};
function pause(){playing=false;videos.forEach(v=>v.pause());$('replay-play').textContent='播放三路';}
function seek(t){pause();videos.forEach(v=>{if(Number.isFinite(v.duration))v.currentTime=Math.max(0,Math.min(t,v.duration));});}
$('replay-play').onclick=async()=>{if(playing){pause();return;}try{await Promise.all(videos.map(v=>v.play()));playing=true;$('replay-play').textContent='暂停三路';}catch(e){pause();$('result-error').textContent='视频播放失败：'+e.message;}};
$('replay-seek').oninput=e=>{const duration=Math.min(...videos.map(v=>v.duration));if(Number.isFinite(duration))seek(duration*Number(e.target.value)/1000);};
function animate(){const master=videos[0];const duration=Math.min(...videos.map(v=>v.duration));if(Number.isFinite(duration)&&duration>0){$('replay-time').textContent=master.currentTime.toFixed(2)+' / '+duration.toFixed(2)+' s';if(playing){$('replay-seek').value=1000*master.currentTime/duration;videos.slice(1).forEach(v=>{if(Math.abs(v.currentTime-master.currentTime)>.04)v.currentTime=master.currentTime;});}}requestAnimationFrame(animate);}animate();
videos[0].onended=pause;
videos.forEach((v,i)=>v.onerror=()=>{$('result-error').textContent='无法解码 '+names[i]+'：'+(v.error?v.error.message:'未知错误');});
function showResult(r){pause();selectedRun=r.run;$('runs').value=r.run;mode(true);
 $('result-heading').textContent=r.run+' · '+r.prediction_requests+' 次预测 · '+((r.enabled_sides||['left']).join('+'))+' 执行 · 停止：'+r.stop_reason;
 const badges=$('stage-badges');badges.replaceChildren();
 const stages=r.stages||{};for(const [key,label] of [['bilateral_body_contact','抓持（双侧瓶身接触）'],['lift_50mm_without_support','离桌≥50mm'],['plate_support_after_lift','放盘支撑'],['release_on_plate','盘内松爪']]){const span=document.createElement('span');span.className=stages[key]?'pass':'fail';span.textContent=label+'：'+(stages[key]?'完成':'未完成');badges.append(span);}
 $('result-positions').textContent='首帧实际瓶 xyz(m)：'+formatPose(r.first_bottle_pose)+'；盘：'+formatPose(r.first_plate_pose);
 $('result-checkpoint').textContent='checkpoint：'+(r.checkpoint?r.checkpoint.path:'未知')+' · PID '+(r.checkpoint?r.checkpoint.pid:'未知')+' · '+(r.checkpoint?r.checkpoint.source:'未核对');
 $('result-detail').textContent=JSON.stringify(r,null,2);
 names.forEach((name,i)=>{const video=videos[i];video.src=(r.videos||{})[name]||'';video.load();});
 window.pageEvidence.result=r;
}
$('runs').onchange=async e=>{if(!e.target.value)return;try{const response=await fetch('/runs/'+encodeURIComponent(e.target.value)+'/page_result.json');if(!response.ok)throw Error('无法读取结果');showResult(await response.json());}catch(e){$('result-error').textContent=e.message;}};
$('view-live').onclick=()=>mode(false);$('view-replay').onclick=()=>mode(true);
async function poll(){if(polling)return;polling=true;const abort=new AbortController();const timeout=setTimeout(()=>abort.abort(),1800);try{const response=await fetch('/model-status.json',{cache:'no-store',signal:abort.signal});if(!response.ok)throw Error('状态请求失败');const s=await response.json();lastStatus=performance.now();paint(s);}catch(e){unknown();}finally{clearTimeout(timeout);polling=false;}}
setInterval(poll,500);poll();setInterval(()=>{if(performance.now()-lastStatus>2500)unknown();$('three').src='/mosaic.jpg?t='+Date.now();},50);
</script></body></html>'''

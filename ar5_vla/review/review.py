"""Review frozen three-camera AR5 recordings on the workstation; reads original data only."""
import argparse
import base64
from bisect import bisect_left
import collections
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

BATCH = __AR5_REVIEW_BATCH__
CAMERAS = (("cam_high","固定视角"), ("cam_left_wrist","左腕 · VD"), ("cam_right_wrist","右腕 · BK"))
STAGES = ("初始", "闭爪与开爪指令之间的中点", "开爪指令后约 1 秒", "末帧")


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def thumbnail_frames(video, indices):
    """Decode chosen segment-local frame numbers in a single process."""
    numbers = sorted(set(indices))
    expr = "+".join(f"eq(n\\,{n})" for n in numbers)
    with tempfile.TemporaryDirectory(prefix="ar5-view-images-") as stage:
        dest = Path(stage)
        proc = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(video),
                               "-vf", f"select={expr},scale=320:-2", "-vsync", "0",
                               "-threads", "1", "-q:v", "3", str(dest/"%03d.jpg")],
                              capture_output=True, text=True)
        frames = sorted(dest.glob("*.jpg"))
        if proc.returncode != 0 or len(frames) != len(numbers):
            raise ValueError(f"提取 {video.name} 失败：{proc.stderr.strip()[:180] or '视频实际帧数不足'}")
        return {n:"data:image/jpeg;base64,"+base64.b64encode(f.read_bytes()).decode("ascii")
                for n,f in zip(numbers, frames)}


def nearest(times, target):
    i = bisect_left(times,target)
    if i == len(times):
        return len(times)-1
    if i and target-times[i-1] <= times[i]-target:
        return i-1
    return i


def collect(entry, raw):
    eid, close, reopen = entry
    folder = raw/eid
    item={"episode":eid, "folder":folder.as_uri(), "rows":[], "warnings":[]}
    try:
        summary=read_json(folder/"summary.json")
        with (folder/"frames.jsonl").open(encoding="utf-8") as fp:
            frames=[json.loads(line) for line in fp]
        anchors=[max(fr["camera_host_ns"][cam] for cam,_ in CAMERAS) for fr in frames]
        if not anchors or any(t<=p for p,t in zip(anchors,anchors[1:])) or not anchors[0]<=close<reopen<=anchors[-1]:
            raise ValueError("图像时间戳与本条夹爪记录不符")
        indices=(0,nearest(anchors,(close+reopen)//2),nearest(anchors,reopen+1_000_000_000),len(anchors)-1)
        segments={s["index"]:s["files"] for s in summary["segments"]}
        groups=collections.defaultdict(list)
        for label,i in zip(STAGES,indices):
            fr=frames[i]
            row={"label":label, "frame":fr["frame"], "sec":round((anchors[i]-summary["start_host_ns"])/1e9,3),"views":{}}
            item["rows"].append(row)
            for cam,_ in CAMERAS:
                source=(folder/segments[fr["segment"]][cam]).resolve()
                if not source.is_relative_to(folder.resolve()):
                    raise ValueError("视频路径越出示教目录")
                groups[(cam,source)].append((fr["video_frame"],row))
        for (cam,source), requests in groups.items():
            if not source.is_file():
                item["warnings"].append("缺少 "+source.name)
                continue
            try:
                photos=thumbnail_frames(source,[i for i,row in requests])
                for i,row in requests:
                    row["views"][cam]=photos[i]
            except (ValueError,OSError) as err:
                item["warnings"].append(str(err))
    except (OSError,ValueError,TypeError,KeyError,IndexError) as err:
        item["warnings"].append("读取示教失败："+str(err))
    return item


HTML = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AR5 左臂示教结果复核</title>
<style>
:root{font:16px/1.55 system-ui,sans-serif;color:#162e34;background:#f5f8f8}*{box-sizing:border-box}body{margin:0 auto;padding:18px 24px 32px;max-width:1350px}h1{font-size:25px;margin:0 0 5px}p{margin:5px 0 13px}nav,.form{display:flex;gap:10px;align-items:center;flex-wrap:wrap;padding:10px 0}select,input,button{border:1px solid #9bb5b8;border-radius:5px;background:white;padding:8px;font:inherit;color:inherit}button{cursor:pointer}button:disabled{opacity:.45;cursor:default}button.primary{background:#11685f;color:white;font-weight:600;border-color:#11685f}input{max-width:100%;width:350px}label{display:flex;align-items:center;gap:6px}a{color:#096760}table{width:100%;border-collapse:collapse;table-layout:fixed}td,th{padding:6px;text-align:center;vertical-align:middle;border-bottom:1px solid #d2dedd}th:first-child{width:16%;text-align:left}th{font-size:14px}tr small{display:block;font-weight:normal;color:#375b60}td img{display:block;width:100%;max-height:230px;object-fit:contain}#status,.muted{color:#375b60;font-size:14px}#warning{color:#863b19}.controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap}#title{overflow-wrap:anywhere} @media(max-width:750px){body{padding:10px}th:first-child{width:21%}td,th{padding:2px}th{font-size:12px}nav{gap:5px}h1{font-size:21px}}
</style><h1>左臂示教结果复核</h1><p>看初始摆放、转运和松开后的结果，按每条真实画面填写任务及结果。中间截图按指令时间选取；画面不足以判断时，可查看原视频或选「看不清」。</p>
<nav><button id="prev">上一条</button><select id="choose" aria-label="选择示教"></select><button id="next">下一条</button><span id="status"></span></nav><div class="controls"><strong id="title"></strong><a id="folder" target="_blank" rel="noopener">查看本条原始文件</a></div><div id="warning"></div>
<table><thead><tr><th>取帧时点</th><th>固定视角</th><th>左腕 · VD</th><th>右腕 · BK</th></tr></thead><tbody id="grid"></tbody></table>
<div class="form"><label>任务描述<input id="task" placeholder="按本条画面填写"></label><label>结果<select id="outcome"><option value="unreviewed">未复核</option><option value="success">成功</option><option value="failure">失败</option><option value="uncertain">看不清</option></select></label><label>说明<input id="note" placeholder="可记下抓空、滑落或无法判断的原因"></label></div>
<div class="controls"><button class="primary" id="savecsv">导出本页全部条目的 CSV</button><span id="cache" class="muted"></span></div>
<script id="source" type="application/json">__DATA__</script><script>
const docs=JSON.parse(document.querySelector('#source').textContent), el=id=>document.getElementById(id);
const cams=['cam_high','cam_left_wrist','cam_right_wrist'];
const cacheKey='ar5.left.review.20261203.v1';let notes={};let ix=0,storageAvailable=true;
try { notes=JSON.parse(localStorage.getItem(cacheKey)||'{}')||{} } catch(e){ storageAvailable=false }
function cache(){
 try{localStorage.setItem(cacheKey,JSON.stringify(notes))}catch(e){storageAvailable=false}
 el('cache').textContent=storageAvailable?'浏览器已暂存本机填写内容；请导出 CSV 留存。':'当前浏览器无法暂存；请在关闭页面前导出 CSV。';
}
function rec(d){return notes[d.episode]||{task:'',outcome:'unreviewed',note:''}}
function counts(){el('status').textContent='本页 '+docs.length+' 条，已复核 '+docs.filter(d=>rec(d).outcome!=='unreviewed').length+' 条'}
function save(){const d=docs[ix]; notes[d.episode]={task:el('task').value,outcome:el('outcome').value,note:el('note').value};cache();counts()}
function view(i){ix=i; const d=docs[ix], n=rec(d);
 el('choose').selectedIndex=ix;el('prev').disabled=!ix;el('next').disabled=ix===docs.length-1;
 el('title').textContent=d.episode; el('folder').href=d.folder;el('warning').textContent=d.warnings.join('；');
 el('grid').replaceChildren();for(const row of d.rows){
  const tr=document.createElement('tr'), th=document.createElement('th');th.textContent=row.label;const info=document.createElement('small');info.textContent='第 '+row.frame+' 帧 · '+row.sec.toFixed(3)+' 秒';th.append(info);tr.append(th);
  for(const cam of cams){const td=document.createElement('td');if(row.views[cam]){const img=document.createElement('img');img.src=row.views[cam];img.alt=cam+' 第 '+row.frame+' 帧';td.append(img)}else td.textContent='缺少画面'; tr.append(td)}el('grid').append(tr)}
 el('task').value=n.task;el('outcome').value=n.outcome;el('note').value=n.note;counts()}
for(const d of docs){const o=document.createElement('option');o.textContent='本批第 '+d.no+' 条 · '+d.episode.slice(-8);el('choose').append(o)}
el('choose').onchange=()=>view(el('choose').selectedIndex);el('prev').onclick=()=>view(ix-1);el('next').onclick=()=>view(ix+1);
for(const field of ['task','outcome','note'])el(field).addEventListener('input',save);
function csvCell(x){let s=String(x??'');if(/^[=+@\\x09\\x0d-]/.test(s))s="'"+s;return '"'+s.replaceAll('"','""')+'"'}
function csvText(){const rows=[['batch_no','episode','operator_task_language','operator_success','operator_reason','review_status']];for(const d of docs){const r=rec(d);rows.push([d.no,d.episode,r.task,({success:'true',failure:'false'})[r.outcome]??'',r.note,r.outcome])}return '\\ufeff'+rows.map(row=>row.map(csvCell).join(',')).join('\\r\\n')+'\\r\\n'}
function download(){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([csvText()],{type:'text/csv;charset=utf-8'}));a.download='AR5_left_visual_review.csv';document.body.append(a);a.click();setTimeout(()=>{URL.revokeObjectURL(a.href);a.remove()},60000)}
el('savecsv').onclick=download;view(0);cache();
</script></html>'''


def main(argv=None):
    parser=argparse.ArgumentParser(description="离线复核本批三路录像；在浏览器标注任务和结果，导出 CSV")
    parser.add_argument("--raw", type=Path, default=Path.home()/"projects/XRoboToolkit-Teleop-Sample-Python/logs/ar5_capture_episodes", help="录制根目录")
    parser.add_argument("--out", type=Path, help="新 HTML 文件的路径")
    parser.add_argument("--episode",type=int,choices=range(1,len(BATCH)+1),metavar="1-30", help="只查看指定批内编号")
    parser.add_argument("--open",action="store_true",help="生成后用默认浏览器打开")
    args=parser.parse_args(argv)
    raw=args.raw.expanduser().resolve()
    if not raw.is_dir(): parser.error("找不到录制根目录："+str(raw))
    if not shutil.which("ffmpeg"): parser.error("找不到 ffmpeg")
    if args.out is not None:
        out=args.out.expanduser().resolve()
    else:
        base=Path.home()/"projects/vla-robotics-pipeline/local-audit/real-data"
        base.mkdir(parents=True,exist_ok=True)
        out=Path(tempfile.mkdtemp(prefix="ar5-left-view-",dir=base))/"review.html"
    if out.is_relative_to(raw): parser.error("请将 HTML 保存到录制目录以外")
    if out.exists(): parser.error("输出路径已存在，请改用新的 HTML 路径："+str(out))
    out.parent.mkdir(parents=True,exist_ok=True)
    docs=[]
    for i,entry in enumerate(BATCH,1):
        if args.episode and i!=args.episode: continue
        print(f"提取本批第 {i} 条（三路视频）", flush=True)
        d=collect(entry,raw); d["no"]=i; docs.append(d)
    encoded=json.dumps(docs,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
    with out.open("x",encoding="utf-8") as fp:
        fp.write(HTML.replace("__DATA__",encoded))
    missing=sum(bool(d['warnings']) for d in docs)
    if missing:
        print(f"有 {missing} 条含缺少画面或读取提示，打开页面可查看原因。")
    print("用浏览器打开以下文件：",out,sep="\n")
    if args.open:
        import webbrowser
        if not webbrowser.open(out.as_uri()):
            print("浏览器未自动打开，请在文件管理器中双击上面列出的 HTML。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

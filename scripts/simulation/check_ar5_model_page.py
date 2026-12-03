#!/usr/bin/env python3
"""Two real browser-driven B model runs, serial, one scene and one checkpoint."""
from __future__ import annotations
import argparse,base64,json,os,signal,subprocess,sys,threading,time
from datetime import datetime,timezone
from pathlib import Path
from urllib.request import Request,urlopen

ROOT=Path(__file__).resolve().parents[2]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    stopped=threading.Event()
    def stop(*_args):stopped.set();raise KeyboardInterrupt('bounded browser check interrupted')
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,stop)
    logs=[];processes=[];session=None
    def spawn(argv,name):
        log=(output/name).open('x');logs.append(log)
        proc=subprocess.Popen(argv,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',MUJOCO_GL='egl',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
        processes.append(proc);return proc
    page=spawn([sys.executable,'-B','scripts/simulation/check_ar5_model_closed_loop.py',
        '--web','--startup-mode','reset','--execution-horizon','16','--port','8770','--session-max-seconds','360'],'page.log')
    profile=output/'firefox_profiles';profile.mkdir()
    driver=spawn(['/snap/firefox/current/usr/lib/firefox/geckodriver','--host','127.0.0.1','--port','8782','--log','error','--profile-root',str(profile)],'geckodriver.log')
    wd='http://127.0.0.1:8782';web='http://127.0.0.1:8770'
    def request(endpoint,method,path,data=None,timeout=10):
        req=Request(endpoint+path,data=json.dumps(data).encode() if data is not None else None,
                    method=method,headers={'Content-Type':'application/json'})
        try:
            with urlopen(req,timeout=timeout) as response:return json.load(response)
        except Exception as error:
            if hasattr(error,'read'):raise RuntimeError(error.read().decode()) from error
            raise
    def api(method,path,value=None,timeout=30):
        data=request(wd,method,path,value,timeout).get('value')
        if isinstance(data,dict) and data.get('error'):raise RuntimeError(data)
        return data
    def status():return request(web,'GET','/model-status.json')
    def wait_until(fn,limit):
        deadline=time.monotonic()+limit;last=None
        while time.monotonic()<deadline and not stopped.is_set():
            if page.poll() is not None:raise RuntimeError('model page exited: '+str(page.returncode))
            try:
                value=fn()
                if value:return value
            except Exception as error:last=error
            time.sleep(.15)
        raise TimeoutError('bounded browser wait expired: '+str(last))
    results=[]
    try:
        wait_until(lambda:request(wd,'GET','/status'),15)
        value=api('POST','/session',{'capabilities':{'alwaysMatch':{'browserName':'firefox',
            'moz:firefoxOptions':{'binary':'/snap/firefox/current/usr/lib/firefox/firefox','args':['-headless'],
                                 'prefs':{'browser.shell.checkDefaultBrowser':False,'layout.css.devPixelsPerPx':'1.0'}}}}},40)
        session=value['sessionId'];base='/session/'+session
        api('POST',base+'/window/rect',{'width':1440,'height':900})
        wait_until(lambda:status().get('phase')=='ready',25)
        api('POST',base+'/url',{'url':web+'/'})
        def js(script,args=None):return api('POST',base+'/execute/sync',{'script':script,'args':args or []})
        def click(element):api('POST',base+'/element/'+element+'/click',{})
        def element(css):return api('POST',base+'/element',{'using':'css selector','value':css})['element-6066-11e4-a52e-4f735466cecf']
        wait_until(lambda:js("return document.getElementById('three').naturalWidth===1920 && !document.getElementById('bottle-apply').disabled;"),10)
        checkpoint=None
        for index,offsets in enumerate(((0,0,0,0),(3,-3,2,2))):
            before=status()['preparation_id']
            js("for(let i=0;i<4;i++){document.getElementById(['bottle-x','bottle-y','plate-x','plate-y'][i]).value=arguments[0][i];} return true;",[list(offsets)])
            click(element('#bottle-apply'))
            wait_until(lambda:(lambda s:s['phase']=='ready' and s['preparation_id']>before and s['preview_ready'])(status()),15)
            wait_until(lambda:js("return !document.getElementById('start-model').disabled;"),10)
            preview=status()
            expected_bottle=[.55+offsets[0]/100,.25+offsets[1]/100]
            expected_plate=[.55+offsets[2]/100,-.02+offsets[3]/100]
            assert max(abs(a-b) for a,b in zip(preview['actual_bottle_pose'],expected_bottle))<.001
            assert max(abs(a-b) for a,b in zip(preview['actual_plate_pose'],expected_plate))<1e-9
            current=preview['checkpoint']
            if checkpoint is None:checkpoint=current
            assert current['path']==checkpoint['path'] and current['pid']==checkpoint['pid']
            click(element('#start-model'))
            finished=wait_until(lambda:(lambda s:s if s['phase']=='finished' and s.get('latest_result') and s['latest_result']['offsets_cm']==list(offsets) else None)(status()),175)
            result=finished['latest_result']
            assert result['first_request_three_rgb_verified'],result
            assert result['same_checkpoint_before_after'] and result['checkpoint']['pid']==checkpoint['pid']
            assert len(result['videos'])==3 and result['media_error'] is None,result
            assert result['execution_horizon']==16 and result['startup_mode']=='reset'
            assert max(abs(a-b) for a,b in zip(result['first_bottle_pose'],expected_bottle))<.001
            assert max(abs(a-b) for a,b in zip(result['first_plate_pose'],expected_plate))<1e-9
            wait_until(lambda:js("return window.pageEvidence.result && window.pageEvidence.result.run===arguments[0];",[result['run']]),10)
            decoded=wait_until(lambda:js("const vs=[...document.querySelectorAll('#players video')];return vs.every(v=>v.readyState>=2&&v.videoWidth===640&&v.videoHeight===480&&Number.isFinite(v.duration)) ? vs.map(v=>({width:v.videoWidth,height:v.videoHeight,duration:v.duration,error:v.error?String(v.error.message):null})) : false;"),20)
            click(element('#replay-play'));time.sleep(.8)
            playback=js("return [...document.querySelectorAll('#players video')].map(v=>({time:v.currentTime,paused:v.paused,error:v.error?String(v.error.message):null,decodedFrames:v.getVideoPlaybackQuality().totalVideoFrames}));")
            assert all(v['time']>.25 and not v['paused'] and not v['error'] and v['decodedFrames']>0 for v in playback),playback
            js("const slider=document.getElementById('replay-seek');slider.value=400;slider.dispatchEvent(new Event('input',{bubbles:true}));return true;")
            time.sleep(.4)
            sought=js("return [...document.querySelectorAll('#players video')].map(v=>v.currentTime);")
            assert max(sought)-min(sought)<.08,sought
            screenshot=api('GET',base+'/screenshot')
            (output/f'round_{index+1}_result.png').write_bytes(base64.b64decode(screenshot))
            result['browser_acceptance']={'three_video_metadata':decoded,'playing':playback,
                'shared_seek_times_s':sought,'preview_bottle_pose':preview['actual_bottle_pose'],
                'preview_plate_pose':preview['actual_plate_pose'],'all_passed':True}
            results.append(result)
            (output/'acceptance.json').write_text(json.dumps({'browser_driven':True,'rounds':results},ensure_ascii=False,indent=2)+'\n')
        assert results[0]['run']!=results[1]['run']
        print(json.dumps({'accepted_rounds':len(results),'output':str(output),'results':[
            {'run':r['run'],'offsets_cm':r['offsets_cm'],'requests':r['prediction_requests'],
             'stages':r['stages'],'first_input_verified':r['first_request_three_rgb_verified'],
             'all_three_videos_played':r['browser_acceptance']['all_passed']} for r in results]},ensure_ascii=False))
    finally:
        if session:
            try:api('DELETE','/session/'+session,timeout=10)
            except Exception:pass
        for proc in reversed(processes):
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL);proc.wait(timeout=5)
        for log in logs:log.close()
    return 0


if __name__=='__main__':raise SystemExit(main())

"""Zero point of r6_opentrain_lag.py: recordings known to be in step (three of r6/cohort's, by loudness), through this harvest's own
pipeline. Needs r6/cohort's eval/r6_cohort_clips.json:  python eval/r6_opentrain_lag_zero.py CLIPS.json EMPTY_FOLDER"""
import sys,os,subprocess,json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, 'eval')]; H = sys.argv[2]
import numpy as np, torch, cv2
import r6_opentrain_harvest as V, r6_opentrain_lag as L
from hush.recognizer import Recognizer; from hush.adapt import Tokenizer,to_input; from hush.roi import interpolate,mouth_crops; from r6_opentrain_fast import prepare,encode
J=json.load(open(sys.argv[1])); jobs=[]
for s,rec in (('S04','R019'),('S06','R032'),('S07','R037')):
    c=[c for c in J['speakers'][s]['clips'] if c['rec']==rec and 3<c['end']-c['start']<9]; jobs.append((s,rec,c[::max(1,len(c)//9)][:9]))
import onnx_asr; asr=onnx_asr.load_model('nemo-parakeet-tdt-0.6b-v2',quantization='int8',providers=['CPUExecutionProvider']).with_timestamps()
torch.set_num_threads(2); r=Recognizer(device='cpu',beam=5,fast=False); tok=Tokenizer(r.token_list); m=prepare(r.model).eval()
al=[]
def BOX(b,w,h):
    x,y,bw,bh=b; m=int(.25*bw); x0=max(0,x-m)//2*2; y0=max(0,y-m)//2*2; return x0,y0,int(min(w-x0,bw+2*m))//2*2,int(min(h-y0,bh+2*m))//2*2
for s,rec,cs in jobs:
    u=J['recordings'][rec]['video']; f=f'{H}/{rec}.mp4'
    if not os.path.exists(f): subprocess.run(['curl','-sSL','--fail','-m','200','-o',f,u.replace(' ','%20')],check=True)
    out=[]
    for c in cs:
        a,b=c['start']-.2,c['end']+.2; x0,y0,w,h=0,0,*[int(v) for v in subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height','-of','csv=p=0',f],text=True).strip().split(',')[:2]]
        fr=V.grey_frames(f,a,b,BOX(c['box'],w,h),1.0); t=V.one_face_tracker(); lm=[t.track(x,i*40)[0] for i,x in enumerate(fr)]; t.close()
        if sum(l is None for l in lm)>len(lm)*.1: print('no face', c['name'], c['box'], sum(l is None for l in lm), len(lm)); continue
        x=mouth_crops([cv2.cvtColor(q,cv2.COLOR_RGB2GRAY) for q in fr],interpolate(lm)); ws=V.words_of(asr.recognize(V.audio(f,a,b),sample_rate=V.SR),0)
        with torch.no_grad(), torch.autocast('cpu',dtype=torch.bfloat16): lo=m.ctc.ctc_lo(encode(m,to_input(x).unsqueeze(0)))
        d=L.word_lags(lo.float().log_softmax(-1)[0].numpy(),[(q[0],q[1]) for q in ws],tok)
        if d is not None: out.append(round(float(np.median(d)),2))
    print(s,'size',w,h,'lag per clip',out,'median',np.median(out) if out else None,flush=True); al+=out
print('all',len(al),'median',np.median(al))

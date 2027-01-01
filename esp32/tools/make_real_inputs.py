"""Check the four small models on real public data and pick 20 inputs per model for the ESP32.
Run in a folder that holds: cifar-10-batches-bin/ (CIFAR-10 binary version), sc/ (speech_commands_test_set_v0.02),
coco/ (COCO 2017 photos named in pick.csv), pick.csv (first 100 "no person" and first 100 "person" rows of MLPerf Tiny's
vww01/y_labels.csv) and ad.bin (MLPerf Tiny's normal_id_01_00000000_hist_librosa.bin).
  python make_real_inputs.py <esp32 folder> <accuracy.json>
Word features follow MLPerf Tiny's get_dataset.py (MFCC, 30 ms window, 20 ms step, 10 coefficients).
"""
import glob,hashlib,json,os,sys,wave,numpy as np
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import tensorflow as tf
from PIL import Image
from ai_edge_litert.interpreter import Interpreter,OpResolverType
M=sys.argv[1]+'/main/models/'; acc={}
def net(m,res=OpResolverType.AUTO):
    it=Interpreter(M+m+'.tflite',num_threads=2,experimental_op_resolver_type=res); it.allocate_tensors(); a,b=it.get_input_details()[0],it.get_output_details()[0]
    def f(x): it.set_tensor(a['index'],x.reshape(a['shape'])); it.invoke(); return it.get_tensor(b['index']).ravel().copy()
    return f,a['quantization']
q=lambda x,s: np.clip(np.round(x/s[0])+s[1],-128,127).astype(np.int8)
rng=np.random.default_rng(2027); out={}
# images
raw=np.fromfile('cifar-10-batches-bin/test_batch.bin',np.uint8).reshape(-1,3073); y=raw[:,0].astype(int); X=raw[:,1:].reshape(-1,3,32,32).transpose(0,2,3,1)
f,s=net('ic'); Xi=(X.astype(int)-128).astype(np.int8); p=np.array([f(x).argmax() for x in Xi]); acc['ic']=dict(data='CIFAR-10 test set',n=len(y),correct=int((p==y).sum()))
i=np.concatenate([rng.choice(np.where(y==c)[0],2,False) for c in range(10)]); out['ic'],out['ic_y']=Xi[i],y[i]
# people
L=[l.strip().split(',') for l in open('pick.csv')]; f,s=net('vww'); X,Y=[],[]
for n,l in L:
    pth='coco/'+n.replace('.bin','.jpg')
    if os.path.exists(pth): X.append(np.array(Image.open(pth).convert('RGB').resize((96,96),Image.BILINEAR))); Y.append(int(l))
X,Y=np.array(X),np.array(Y); Xi=q(X/255.0,s); p=np.array([f(x).argmax() for x in Xi]); acc['vww']=dict(data='COCO 2017 photos from the MLPerf Tiny list, first 100 per class',n=len(Y),correct=int((p==Y).sum()))
i=np.concatenate([rng.choice(np.where(Y==c)[0],10,False) for c in (0,1)]); out['vww'],out['vww_y']=Xi[i],Y[i]
# words
W=["down","go","left","no","off","on","right","stop","up","yes","_silence_","_unknown_"]
mel=tf.signal.linear_to_mel_weight_matrix(40,257,16000,20.0,4000.0)
def mfcc(p):
    w=wave.open(p); a=np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32); a=a/max(a.max(),1); a=np.pad(a,(0,max(0,16000-len(a))))[:16000]
    S=tf.abs(tf.signal.stft(a,480,320,None,tf.signal.hann_window)); return tf.signal.mfccs_from_log_mel_spectrograms(tf.math.log(tf.tensordot(S,mel,1)+1e-6))[...,:10].numpy()
f,s=net('kws'); X,Y=[],[]
for c,w in enumerate(W):
    for p in sorted(glob.glob(f'sc/{w}/*.wav')): X.append(mfcc(p)); Y.append(c)
X,Y=np.array(X),np.array(Y); print(X.shape); Xi=q(X,s); p=np.array([f(x).argmax() for x in Xi]); acc['kws']=dict(data='speech_commands_test_set_v0.02',n=len(Y),correct=int((p==Y).sum()))
i=np.concatenate([rng.choice(np.where(Y==c)[0],2 if c<8 else 1,False) for c in range(12)]); out['kws'],out['kws_y']=Xi[i],Y[i]
# machine sounds
f,s=net('ad'); A=np.fromfile('ad.bin','<f4').reshape(-1,640); print('ad windows',A.shape,A.min(),A.max()); out['ad']=q(A[:20],s)
np.savez(sys.argv[1]+'/real_inputs.npz',**out)
for k in acc: acc[k].update(accuracy=round(acc[k]['correct']/acc[k]['n'],4),model_sha256=hashlib.sha256(open(M+k+'.tflite','rb').read()).hexdigest())
json.dump(dict(what='Top-1 accuracy of the MLPerf Tiny INT8 models on real data, LiteRT 2.4.1 on a PC',models=acc),open(sys.argv[2],'w'),indent=1)

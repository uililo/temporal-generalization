import io
import re
import pandas as pd
from pydub import AudioSegment
from tqdm import tqdm
import sklearn
from pathlib import Path
from sklearn import linear_model, preprocessing
import numpy as np
import amfm_decompy.pYAAPT as pYAAPT
import amfm_decompy.basic_tools as basic


spk_list = ['1272', '174', '2078', '1462', '1673', '1919']

ali = pd.read_csv('../data/LibriSpeech/forced_alignment/dev-clean.ali', delimiter=' ')
ali['spk_id'] = list(map(lambda x: re.match('([0-9]+)-*',x).group(1), ali.utt_id.values))
ali['utt_only'] = list(map(lambda x: re.search('-([0-9]+)-*',x).group(1), ali.utt_id.values))

def regress(feat, y):
    reg = linear_model.Ridge().fit(feat, y)
    print('score: %s'%(reg.score(feat,y)))
    print('mse loss: %.2f'%sklearn.metrics.mean_squared_error(reg.predict(feat),y))
    pd = reg.coef_.reshape(-1)/np.linalg.norm(reg.coef_)
    feat_new = feat - np.outer(np.dot(feat,pd),pd)
    proj = np.dot(feat,pd)

    return reg, pd, feat_new, proj

all_y = []
all_feat = []
for spk in tqdm(spk_list):
    utt_set = set(ali[ali.spk_id == str(spk)].utt_id.values)
    for utt in utt_set:
        utt_only = re.search('-([0-9]+)-*',utt).group(1)
        flac = AudioSegment.from_file('../data/LibriSpeech/dev-clean/%s/%s/%s.flac'%(str(spk),utt_only,utt), format='flac')
        stream = io.BytesIO()
        flac.export('tmp.wav', format='wav')
        signal = basic.SignalObj('tmp.wav')
        pitch = pYAAPT.yaapt(signal)
        feat = np.load('../orthogonal-subspaces/features/dev-clean/cpc_big/layer2/orig/%s/%s/%s.npy'%(str(spk),utt_only,utt))
        pitch_exist = np.where(pitch.samp_values!=0)
        all_feat.extend(feat[pitch_exist])
        all_y.extend(np.log(pitch.samp_values[pitch_exist]))
        
regs = []
pds = []
feats = []
projs = []
feat_factored = all_feat
for i in range(2):
    reg, pd, feat_factored, proj = regress(feat_factored, all_y)
    regs.append(reg)
    pds.append(pd)
    feats.append(feat_factored)
    projs.append(proj)


in_dir = Path('../orthogonal-subspaces/features/dev-clean/cpc_big/layer2/orig')
out_dir = Path('pitch_removed')
for spk in spk_list:
    utt_set = set(ali[ali.spk_id == str(spk)].utt_id.values)
    for utt in tqdm(utt_set):
        utt_only = re.search('-([0-9]+)-*',utt).group(1)
        in_path = in_dir / ('%s/%s/%s.npy'%(str(spk),utt_only,utt))
        feat = np.load(in_path)
        feat -= np.outer(np.dot(feat,pds[0]),pds[0])

        relative_path = in_path.relative_to(in_dir)
        out_path = out_dir / relative_path.with_suffix("")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_path, feat)
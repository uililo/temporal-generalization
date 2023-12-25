import numpy as np
import torchaudio
import sklearn
from pathlib import Path
from sklearn import linear_model, preprocessing
import matplotlib.pyplot as plt
import librosa
import re
from sklearn import linear_model, preprocessing
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm

spk_list = ['1272', '174', '2078', '1462', '1673', '1919']


def regress(feat, y):
    reg = linear_model.Ridge().fit(feat, y)
    print('score: %s'%(reg.score(feat,y)))
    print('mse loss: %.2f'%sklearn.metrics.mean_squared_error(reg.predict(feat),y))
    pd = reg.coef_.reshape(-1)/np.linalg.norm(reg.coef_)
    feat_new = feat - np.outer(np.dot(feat,pd),pd)
    proj = np.dot(feat,pd)

    return reg, pd, feat_new, proj

ali = pd.read_csv('../data/LibriSpeech/forced_alignment/dev-clean.ali', delimiter=' ')
ali['spk_id'] = list(map(lambda x: re.match('([0-9]+)-*',x).group(1), ali.utt_id.values))
ali['utt_only'] = list(map(lambda x: re.search('-([0-9]+)-*',x).group(1), ali.utt_id.values))

# train linear regression to obtain "amplitude direction"
all_y = []
all_feat = []
for spk in tqdm(spk_list):
    utt_set = set(ali[ali.spk_id == str(spk)].utt_id.values)
    for utt in utt_set:
        utt_only = re.search('-([0-9]+)-*',utt).group(1)
        # feat = np.load('../orthogonal-subspaces/features/dev-clean/cpc_big/layer2/orig/%s/%s/%s.npy'%(str(spk),utt_only,utt))
        # wav,sr = torchaudio.load('../data/LibriSpeech/dev-clean/%s/%s/%s.flac'%(str(spk),utt_only,utt))
        feat = np.load('amplitude_removed/%s/%s/%s.npy'%(str(spk),utt_only,utt))
        wav,sr = torchaudio.load('../data/LibriSpeech/dev-clean/%s/%s/%s.flac'%(str(spk),utt_only,utt))
        
        wav = wav.numpy().reshape(-1)
        wav = librosa.amplitude_to_db(wav)
        y = []
        for i in range(len(feat)):
            avg = np.mean(wav[i*160:(i+1)*160])
            y.append(avg)
        s = preprocessing.StandardScaler().fit(np.asarray(y).reshape(-1,1))
        y_n = s.transform(np.asarray(y).reshape(-1,1))
        all_y.extend(y)
        all_feat.extend(feat)
all_feat = np.asarray(all_feat)
all_y = np.asarray(all_y)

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

# in_dir = Path('../orthogonal-subspaces/features/dev-clean/cpc_big/layer2/orig')
# out_dir = Path('amplitude_removed')

# in_dir = Path('pitch_removed')
# out_dir = Path('pitch_amplitude_removed')
# for spk in spk_list:
#     utt_set = set(ali[ali.spk_id == str(spk)].utt_id.values)
#     for utt in tqdm(utt_set):
#         utt_only = re.search('-([0-9]+)-*',utt).group(1)
#         in_path = in_dir / ('%s/%s/%s.npy'%(str(spk),utt_only,utt))
#         feat = np.load(in_path)
#         feat -= np.outer(np.dot(feat,pds[0]),pds[0])

#         relative_path = in_path.relative_to(in_dir)
#         out_path = out_dir / relative_path.with_suffix("")
#         out_path.parent.mkdir(parents=True, exist_ok=True)
#         np.save(out_path, feat)
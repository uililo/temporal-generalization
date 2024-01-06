import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import pandas as pd
from collections import Counter
import re

import mne
from mne.datasets import sample
from mne.decoding import (
    CSP,
    GeneralizingEstimator,
    LinearModel,
    Scaler,
    SlidingEstimator,
    Vectorizer,
    cross_val_multiscore,
    get_coef,
)

only_ph = ['AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'EH', 'ER', 'EY', 'IH','IY','OW', 'OY', 'UH', 'UW', 'M', 'N', 'NG', 'R', 'L', 'Y', 'W', 'P', 'B', 'T', 'D', 'K', 'G', 'JH',  'HH', 'F', 'V', 'S', 'Z', 'DH', 'SH', 'CH', 'ZH', 'TH']
dev_clean_spk = ['1272', '174', '2078', '2086', '2428', '251', '2803', '2902', '3000', '3170', '3752', '422', '5536', '5694', '6241', '6295', '652', '777', '8297', '7976', '1462', '1673', '1919', '1988', '1993', '2035', '2277', '2412', '3081', '3536', '3576', '3853', '5338', '5895', '6313', '6319', '6345', '7850', '84', '8842']

def remove_bie(label):
    return re.sub('[0-9]','',label.split('_')[0])

def match_feat_to_labels(feat, spk_ch_utt, ali, window_width=200, frame_rate=100):
    selected_ali = ali[ali.utt_id == spk_ch_utt]
    phone_dur = selected_ali.phone_dur.values * frame_rate
    phone = selected_ali.phone.values
    phone_pos = selected_ali.phone_pos.values
    phone = list(map(remove_bie, phone))

    phone_labels = []
    for dur, ph in zip(phone_dur, phone):
        phone_labels.extend([ph]*round(dur))
        
    if feat.shape[0] < len(phone_labels):
        print('discrepant lengths - feature length: %d, label length: %d'%(feat_len, len(phone_labels)))
    else:
        features = []
        labels = []
        positions = []
        prev_loc = 0
        for dur, ph, pos in zip(phone_dur, phone, phone_pos):
            ph_len = round(dur)
            if ph in only_ph:
                if prev_loc >= window_width/2:
                    if prev_loc + window_width/2 <= feat.shape[0]:
                        ph_feat = feat[int(prev_loc-window_width/2):int(prev_loc+window_width/2)]
                    else:
                        ph_feat = np.pad(feat[int(prev_loc-window_width/2):feat.shape[0]], ((0,int(prev_loc+window_width/2-feat.shape[0])),(0,0)), 'constant', constant_values=0)
                else:
                    if prev_loc + window_width/2 <= feat.shape[0]:
                        ph_feat = np.pad(feat[0:int(prev_loc+window_width/2)], ((int(window_width/2-prev_loc),0),(0,0)), 'constant', constant_values=0)
                    else:
                        ph_feat = np.pad(feat[0:feat.shape[0]], ((int(window_width/2-prev_loc),int(prev_loc+window_width/2-feat.shape[0])),(0,0)), 'constant', constant_values=0)
                positions.append(pos)        
                features.append(ph_feat)
                labels.append(ph)
            prev_loc = prev_loc + ph_len

    return np.array(features), labels, positions

ali = pd.read_csv('../data/LibriSpeech/forced_alignment/dev-clean.ali', delimiter=' ')
ali['spk_id'] = list(map(lambda x: re.match('([0-9]+)-*',x).group(1), ali.utt_id.values))
ali['utt_only'] = list(map(lambda x: re.search('-([0-9]+)-*',x).group(1), ali.utt_id.values))

phone_position = []
for ph_loc in ali.phone.values:
    if ph_loc in ['SIL', 'SPN']:
        phone_position.append(None)
    else:
        m = re.match('([A-Z0-9]+)_([BIES])', ph_loc)
        if m is None:
            raise Exception("Phone identity and position cannot be identified")
        else:
            ph, loc = m.group(1,2)
            if loc in ['B']:
                pos_in_word = 0
            elif loc in ['I', 'E']:
                pos_in_word += 1
            elif loc == 'S':
                pos_in_word = -1
            phone_position.append(int(pos_in_word))
ali['phone_pos'] = phone_position

direc = '../features/dev-clean/logmel/dev-clean'
direc = 'amplitude_removed'
direc = 'pitch_removed'
direc = 'pitch_amplitude_removed'
w = 80

X = []
y = []
spk_list = ['1272', '174', '2078', '1462', '1673', '1919']
phone_positions = []
for spk in tqdm(spk_list):
    utt_set = set(ali[ali.spk_id == str(spk)].utt_id.values)
    for utt in utt_set:
        utt_only = re.search('-([0-9]+)-*',utt).group(1)
        x_features = np.load(direc+'/%s/%s/%s.npy'%(str(spk),utt_only,utt))
        features, labels, phone_pos = match_feat_to_labels(x_features, utt , ali, window_width=w, frame_rate=100)
        X.extend(features)
        y.extend(labels)
        phone_positions.extend(phone_pos)
X = np.array(X)
X = np.swapaxes(X, 1, 2)

ph_pos_count = Counter(list(zip(y,phone_positions)))

def filter_data(X, y, ph_pos, min_freq=20):
    filtered_X=[]
    filtered_y=[]
    for i, ph in enumerate(y):
        if phone_positions[i] == ph_pos:
            if ph_pos_count[(ph, ph_pos)] > min_freq:
                filtered_X.append(X[i])
                filtered_y.append(ph)
    filtered_X = np.array(filtered_X)
    return filtered_X, filtered_y

def train_temporal_generalization(X, y, feat_type, ph_pos):
    clf = make_pipeline(
    # Scaler(epochs.info),
    Vectorizer(),
    LogisticRegression(multi_class='multinomial',solver="lbfgs"),  # liblinear is faster than lbfgs
    )
    # define the Temporal generalization object
    time_gen = GeneralizingEstimator(clf, n_jobs=4, scoring="accuracy", verbose=True)
    # again, cv=3 just for speed
    scores = cross_val_multiscore(time_gen, X, y, cv=3, n_jobs=4)
    # Mean scores across cross-validation splits
    scores = np.mean(scores, axis=0)

    baseline = max(Counter(y).values())/len(y)
    
    fig, ax = plt.subplots()
    ax.plot(np.arange(w)-w/2, np.diag(scores), label="score")
    ax.axhline(baseline, color="k", linestyle="--", label="chance")
    ax.set_xlabel("Frames")
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.axvline(0.0, color="k", linestyle="-")
    ax.set_title("Decoding phone identity over time")
    fig.savefig('%s_%s_diag.png'%(feat_type, str(ph_pos)))

    fig, ax = plt.subplots(1, 1)
    im = ax.imshow(
        scores,
        interpolation="lanczos",
        origin="lower",
        cmap="RdBu_r",
        extent=[-w/2,w/2-1,-w/2,w/2-1],
        vmin=0.0,
        vmax=1,
    )
    ax.set_xlabel("Testing frame")
    ax.set_ylabel("Training frame")
    ax.set_title("Temporal generalization")
    ax.axvline(0, color="k")
    ax.axhline(0, color="k")
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Accuracy")
    fig.savefig('%s_%s_mat.png'%(feat_type,str(ph_pos)))

for p in range(5):
    print(p)
    filtered_X, filtered_y = filter_data(X, y, p)
    train_temporal_generalization(filtered_X, filtered_y, 'amp_pitch_plots/new', p)

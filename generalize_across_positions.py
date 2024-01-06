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
spk_list = ['1272', '174', '2078', '1462', '1673', '1919']

def remove_bie(label):
    return re.sub('[0-9]','',label.split('_')[0])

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

def match_feat_to_labels(feat, spk_ch_utt, ali, left_w, right_w, frame_rate=100):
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
                if prev_loc >= left_w:
                    if prev_loc + right_w <= feat.shape[0]:
                        # no padding
                        ph_feat = feat[int(prev_loc-left_w):int(prev_loc+right_w)]
                    else:
                        # pad to the right
                        ph_feat = np.pad(feat[int(prev_loc-left_w):feat.shape[0]], ((0,int(prev_loc+right_w-feat.shape[0])),(0,0)), 'constant', constant_values=0)
                else:
                    if prev_loc + right_w <= feat.shape[0]:
                        # pad to the left 
                        ph_feat = np.pad(feat[0:int(prev_loc+left_w)], ((int(right_w-prev_loc),0),(0,0)), 'constant', constant_values=0)
                    else:
                        # pad both ways
                        ph_feat = np.pad(feat[0:feat.shape[0]], ((int(left_w-prev_loc),int(prev_loc+right_w-feat.shape[0])),(0,0)), 'constant', constant_values=0)
                # print(ph_feat.shape)
                positions.append(pos)        
                features.append(ph_feat)
                labels.append(ph)
            prev_loc = prev_loc + ph_len

    return np.asarray(features), labels, positions


def filter_data(X, y, phone_positions, ph_pos_count, ph_pos, min_freq=20):
    filtered_X=[]
    filtered_y=[]
    for i, ph in enumerate(y):
        if phone_positions[i] == ph_pos:
            if ph_pos_count[(ph, ph_pos)] > min_freq:
                filtered_X.append(X[i])
                filtered_y.append(ph)
    filtered_X = np.array(filtered_X)
    return filtered_X, filtered_y


def train_temporal_generalization(X, y, left_w, right_w, feat_type, ph_pos):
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
    ax.plot(np.arange(left_w+right_w)-left_w, np.diag(scores), label="score")
    ax.axhline(baseline, color="k", linestyle="--", label="chance")
    ax.set_xlabel("Frames")
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.axvline(0.0, color="k", linestyle="-")
    ax.set_title("Decoding phone identity over time")
    # fig.savefig('%s_%s_diag.png'%(feat_type, str(ph_pos)))

    fig, ax = plt.subplots(1, 1)
    im = ax.imshow(
        scores,
        interpolation="lanczos",
        origin="lower",
        cmap="RdBu_r",
        extent=[-left_w,right_w-1,-left_w,right_w-1],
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
    # fig.savefig('%s_%s_mat.png'%(feat_type,str(ph_pos)))

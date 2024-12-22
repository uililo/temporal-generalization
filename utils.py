import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import pandas as pd
from collections import Counter, defaultdict
import re
import psutil
import sys
import math
from joblib import dump, load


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

fricative = ['HH', 'F', 'V', 'S', 'Z', 'DH', 'SH', 'ZH', 'TH']
nasal = [ 'M', 'N', 'NG' ]
plosive = ['P', 'B', 'T', 'D', 'K', 'G']
affricate = ['JH', 'CH']
monophthong = ['AA', 'AE', 'AH', 'AO', 'EH', 'ER','IH','IY', 'UH', 'UW']
diphthong = ['AW', 'AY', 'EY', 'OW', 'OY']
approximant = ['R', 'L', 'Y', 'W']
vowel = ['AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'EH', 'ER', 'EY', 'IH','IY','OW', 'OY', 'UH', 'UW']
phone_classes = ['fricative','nasal','plosive','affricate','approximant','vowel']

shorthand = ['pp','pf','pn','fp','ff','fn']
contexts = [('plosive', 'plosive'), ('plosive','fricative'), ('plosive', 'nasal'), ('fricative', 'plosive'), ('fricative', 'fricative'), ('fricative', 'nasal')]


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

l = 0
word_len = []

for k in phone_position[1:]:
    if k is None or k==-1:
        word_len.append(l)
        l=0
    elif k == 0:
        word_len.append(l)
        l=1
    else:
        l+=1
word_len.append(l)

word_len_dup = []
for l in word_len:
    if l == 0:
        word_len_dup.append(0)
    else:
        word_len_dup.extend([l]*l)
        
reverse_position = []
for pos,wl in zip(phone_position, word_len_dup):
    if wl==0 or wl==1:
        reverse_position.append(-1)
    else:
        reverse_position.append(wl-pos-1)
        
ali['reverse_pos'] = reverse_position

def remove_bie(label):
    return re.sub('[0-9]','',label.split('_')[0])

# broad phone class
ph_to_bpc = {'SIL':'SIL', 'SPN':'SPN'}
for pc in phone_classes:
    for p in eval(pc):
        ph_to_bpc[p]=pc
    
bpc = []
for p in list(map(remove_bie,ali.phone.values)):
    bpc.append(ph_to_bpc[p])

prev_bpc = ['SIL']
prev_bpc.extend(bpc[:-1])
sub_bpc = bpc[1:]
sub_bpc.append('SIL')

ali['prev_bpc'] = prev_bpc
ali['current_bpc'] = bpc
ali['sub_bpc'] = sub_bpc

def create_feature_window_by_phone(feat, spk_ch_utt, left_w, right_w, phone_class=None, frame_rate=100):
    '''
    Assuming we are using the dev-clean subset, 
    the function takes a feature np.array (feat) of an utterance and the corresponding index (spk_ch_utt),
    and filters it according to the alignment.
    
    In some cases, we also need information like:
    1. Broad phone class (bpc) of the current, previous, or subsequent phone
    2. position of the current phone  
    We might also want to filter features based on the bpc of the current phone
    '''
    
    selected_ali = ali[ali.utt_id == spk_ch_utt]
    features = []
    labels = []
    filtered_phones = []
    
    for i, row in selected_ali.iterrows():
        ph_start = math.ceil(row.start_time*frame_rate)
        ph = remove_bie(row.phone)
        if ph in only_ph:
            if ph_start >= left_w:
                if ph_start + right_w <= feat.shape[0]:
                    # no padding
                    ph_feat = feat[int(ph_start-left_w):int(ph_start+right_w)]
                else:
                    # pad to the right
                    ph_feat = np.pad(feat[int(ph_start-left_w):feat.shape[0]], ((0,int(ph_start+right_w-feat.shape[0])),(0,0)), 'constant', constant_values=0)
            else:
                if ph_start + right_w <= feat.shape[0]:
                    # pad to the left 
                    ph_feat = np.pad(feat[0:int(ph_start+left_w)], ((int(right_w-ph_start),0),(0,0)), 'constant', constant_values=0)
                else:
                    # pad both ways
                    ph_feat = np.pad(feat[0:feat.shape[0]], ((int(left_w-ph_start),int(ph_start+right_w-feat.shape[0])),(0,0)), 'constant', constant_values=0)
            if phone_class is None or ph_to_bpc[ph]==phone_class:
                features.append(ph_feat)
                labels.append(ph)
                filtered_phones.append(i)
    phone_bpc = ali.current_bpc.values[filtered_phones]
    prev_bpc = ali.prev_bpc.values[filtered_phones]
    sub_bpc = ali.sub_bpc.values[filtered_phones]
    phone_pos = ali.phone_pos.values[filtered_phones]
    reverse_pos = ali.reverse_pos.values[filtered_phones]
        
    return np.asarray(features), labels, phone_bpc, prev_bpc, sub_bpc, phone_pos, reverse_pos

def load_utt_feat(direc, utt_list):
    X = []
    y = []
    positions = []
    reverse_positions = []
    for utt in tqdm(utt_list):
        spk, utt_only = re.search('([0-9]+)-([0-9]+)-*',utt).group(1,2)
        x_features = np.load(direc+'/%s/%s/%s.npy'%(str(spk),utt_only,utt))
        features, labels, _, _, _, phone_pos, reverse_pos = create_feature_window_by_phone(x_features, utt, left_w, right_w, frame_rate=fr)
        for i, (p,r) in enumerate(zip(phone_pos, reverse_pos)):
            if 0 <= p < 4 or 0 <= r < 4:
                X.append(features[i])
                y.append(labels[i])
                positions.append(phone_pos[i])
                reverse_positions.append(reverse_pos[i])
    return X, y, positions, reverse_positions

def load_utt_feat_without_pos(direc, utt_list):
    X = []
    y = []
    for utt in tqdm(utt_list):
        spk, utt_only = re.search('([0-9]+)-([0-9]+)-*',utt).group(1,2)
        x_features = np.load(direc+'/%s/%s/%s.npy'%(str(spk),utt_only,utt))
        features, labels, _, _, _, phone_pos, _ = create_feature_window_by_phone(x_features, utt, left_w, right_w, frame_rate=fr)
        for i, p in enumerate(phone_pos):
            if p != -1:
                X.append(features[i])
                y.append(labels[i])
    return X, y

def filter_samples(X, y, positions, reverse_positions, poi, excluded_combinations, reverse=False):
    X_filtered, y_filtered = [], []
    excluded = [(ph,pos) for (ph,pos) in excluded_combinations if pos==poi]
    if reverse:
        positions = reverse_positions
    for i, p in enumerate(positions):
        if p == poi and y[i] not in excluded_combinations:
            X_filtered.append(X[i])
            y_filtered.append(y[i])
    X_filtered = np.asarray(X_filtered)
    X_filtered = np.swapaxes(X_filtered, 1, 2)
    y_filtered = np.asarray(y_filtered)
    return X_filtered, y_filtered

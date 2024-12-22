from utils import *

direc = sys.argv[1]
left_w = 20
right_w = 40
fr = int(sys.argv[2])
name = sys.argv[3]
window_width = left_w+right_w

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
position_filtered = []

for pos,wl in zip(phone_position, word_len_dup):
    if wl<4:
        reverse_position.append(-1)
        position_filtered.append(-1)
    else:
        reverse_position.append(wl-pos-1)
        position_filtered.append(pos)
        
ali['reverse_pos'] = reverse_position
ali['phone_pos'] = position_filtered

train_utts = load('train_test_split/temp_gen/train_utts.pkl')
test_utts = load('train_test_split/temp_gen/test_utts.pkl')

def load_utt_feat(utt_list):
    X = []
    y = []
    positions = []
    reverse_positions = []
    for utt in tqdm(utt_list):
        spk, utt_only = re.search('([0-9]+)-([0-9]+)-*',utt).group(1,2)
        x_features = np.load(direc+'/%s/%s/%s.npy'%(str(spk),utt_only,utt))
        features, labels, _, _, _, phone_pos, reverse_pos = create_feature_window_by_phone(x_features, utt, left_w, right_w, frame_rate=fr)
        for i, (p,r) in enumerate(zip(phone_pos, reverse_pos)):
            if 0 <= p< 4 or 0 <= r < 4:
                X.append(features[i])
                y.append(labels[i])
                positions.append(phone_pos[i])
                reverse_positions.append(reverse_pos[i])
    return X, y, positions, reverse_positions


X_train, y_train, pos_train, reverse_train = load_utt_feat(train_utts)
X_test, y_test, pos_test, reverse_test = load_utt_feat(test_utts)

ph_pos = [(ph,int(pos)) for ph,pos in zip(y_train, pos_train)]
ph_pos_reverse = [(ph,int(pos)) for ph,pos in zip(y_train, reverse_train)]

scores = []
for pos in range(4):
    excluded_combinations = [i for i, v in Counter(ph_pos).items() if v<10 and i[1]==pos]
    X_tr, y_tr = filter_samples(X_train, y_train, pos_train, reverse_train, pos, excluded_combinations)
    X_te, y_te = filter_samples(X_test, y_test, pos_test, reverse_test, pos, excluded_combinations)
    clf = make_pipeline(
    Vectorizer(),
    LogisticRegression(multi_class='multinomial',solver="lbfgs"),
    )
    # define the Temporal generalization object
    time_gen = GeneralizingEstimator(clf, n_jobs=-1, scoring="accuracy", verbose=True)
    time_gen.fit(X_tr,y_tr)
    scores.append(time_gen.score(X_te, y_te))
    
dump(scores,'scores/temp_gen/short_words_removed/%s'%name)

scores_r = []
for pos in range(4):
    excluded_combinations = [i for i, v in Counter(ph_pos_reverse).items() if v<10 and i[1]==pos]
    X_tr, y_tr = filter_samples(X_train, y_train, pos_train, reverse_train, pos, excluded_combinations, reverse=True)
    X_te, y_te = filter_samples(X_test, y_test, pos_test, reverse_test, pos, excluded_combinations, reverse=True)
    clf = make_pipeline(
    Vectorizer(),
    LogisticRegression(multi_class='multinomial',solver="lbfgs"),
    )
    # define the Temporal generalization object
    time_gen = GeneralizingEstimator(clf, n_jobs=-1, scoring="accuracy", verbose=True)
    time_gen.fit(X_tr,y_tr)
    scores_r.append(time_gen.score(X_te, y_te))
    
dump(scores_r,'scores/temp_gen/short_words_removed/%s_reverse'%name)
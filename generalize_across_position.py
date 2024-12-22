from utils import *

direc = sys.argv[1]
fr = int(sys.argv[2])
left_w = 40
right_w = 40

X = defaultdict(list)
y = defaultdict(list)
for spk in tqdm(dev_clean_spk):
    utt_set = sorted(list(set(ali[ali.spk_id == str(spk)].utt_id.values)))
    for utt in utt_set:
        utt_only = re.search('-([0-9]+)-*',utt).group(1)
        x_features = np.load(direc+'/%s/%s/%s.npy'%(str(spk),utt_only,utt))
        features, labels, _, _, _, phone_pos, _ = create_feature_window_by_phone(x_features, utt , left_w, right_w, 'vowel', frame_rate=fr)
        for i, p in enumerate(phone_pos):
            if p>=0 and p<4:
                X[p].append(features[i])
                y[p].append(labels[i])
                
X_train = dict()
y_train = dict()
X_test = dict()
y_test = dict()
for i in tqdm(range(4)):
    X_subset = np.asarray(X[i])
    X_subset = np.swapaxes(X_subset, 1, 2)
    y_subset = np.asarray(y[i])
    train_samples_id = load('train_test_split/cross_pos/train/pos_%d_sample_id.pkl'%i)
    test_samples_id = load('train_test_split/cross_pos/test/pos_%d_sample_id.pkl'%i)
    X_tr, y_tr = X_subset[train_samples_id], y_subset[train_samples_id]
    X_te, y_te = X_subset[test_samples_id], y_subset[test_samples_id]
    X_train[i], y_train[i], X_test[i], y_test[i] = X_tr, y_tr, X_te, y_te

clf = make_pipeline(
Vectorizer(),
LogisticRegression(multi_class='multinomial',solver="lbfgs"),  # liblinear is faster than lbfgs
)
time_decod = SlidingEstimator(clf, n_jobs=-1, scoring="accuracy", verbose=True)

train_scores = []
test_scores = []
for i in tqdm(range(4)):
    scores = []
    X_tr, y_tr = X_train[i], y_train[i]
    time_decod = SlidingEstimator(clf, n_jobs=-1, scoring="accuracy", verbose=True)
    time_decod.fit(X_tr,y_tr)
    print("finished fitting")
    train_scores.append(time_decod.score(X_tr, y_tr))
    for j in range(4):
        X_te, y_te = X_test[j], y_test[j]
        scores.append(time_decod.score(X_te,y_te))
    test_scores.append(scores)
    del time_decod
    
dump(test_scores,'scores/cross_position/%s'%sys.argv[3])
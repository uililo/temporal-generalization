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
        features, labels, current_bpc, prev_bpc, sub_bpc, _, _ = create_feature_window_by_phone(x_features, utt , left_w, right_w, 'vowel', frame_rate=fr)
        for i, (p_bpc, s_bpc) in enumerate(zip(prev_bpc, sub_bpc)):
            ctx = (p_bpc,s_bpc)
            if ctx in contexts:
                X[ctx].append(features[i])
                y[ctx].append(labels[i])
print(psutil.virtual_memory().percent)

X_train = dict()
y_train = dict()
X_test = dict()
y_test = dict()
for i in tqdm(range(6)):
    ctx = contexts[i]
    sh = shorthand[i]
    X_subset = np.asarray(X[ctx])
    X_subset = np.swapaxes(X_subset, 1, 2)
    y_subset = np.asarray(y[ctx])
    train_samples_id = load('train_test_split/cross_ctx/train/%s_%s_sample_id.pkl'%ctx)
    test_samples_id = load('train_test_split/cross_ctx/test/%s_%s_sample_id.pkl'%ctx)
    X_tr, y_tr = X_subset[train_samples_id], y_subset[train_samples_id]
    X_te, y_te = X_subset[test_samples_id], y_subset[test_samples_id]
    X_train[sh], y_train[sh], X_test[sh], y_test[sh] = X_tr, y_tr, X_te, y_te

clf = make_pipeline(
Vectorizer(),
LogisticRegression(multi_class='multinomial',solver="lbfgs"),  # liblinear is faster than lbfgs
)
time_decod = SlidingEstimator(clf, n_jobs=-1, scoring="accuracy", verbose=True)

train_scores = []
test_scores = []
for sh in tqdm(shorthand):
    print(sh)
    scores = []
    X_tr, y_tr = X_train[sh], y_train[sh]
    time_decod = SlidingEstimator(clf, n_jobs=-1, scoring="accuracy", verbose=True)
    time_decod.fit(X_tr,y_tr)
    print("finished fitting")
    train_scores.append(time_decod.score(X_tr, y_tr))
    for j in shorthand:
        X_te, y_te = X_test[j], y_test[j]
        scores.append(time_decod.score(X_te,y_te))
    test_scores.append(scores)
    del time_decod
    
dump(test_scores,'scores/cross_context/%s'%sys.argv[3])
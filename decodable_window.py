from utils import *

direc = sys.argv[1]
fr = int(sys.argv[2])
left_w = 80
right_w = 80

def load_utt_feat_without_pos(utt_list):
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
    X = np.asarray(X)
    X = np.swapaxes(X, 1, 2)
    y = np.asarray(y)
    return X, y

train_utts = load('train_test_split/temp_gen/train_utts.pkl')
test_utts = load('train_test_split/temp_gen/test_utts.pkl')

X_tr, y_tr = load_utt_feat_without_pos(train_utts)
X_te, y_te = load_utt_feat_without_pos(test_utts)

clf = make_pipeline(
Vectorizer(),
LogisticRegression(multi_class='multinomial',solver="lbfgs"),  # liblinear is faster than lbfgs
)
train_scores = []
test_scores = []
time_decod = SlidingEstimator(clf, n_jobs=-1, scoring="accuracy", verbose=True)
time_decod.fit(X_tr,y_tr)
train_scores = time_decod.score(X_tr, y_tr)
test_scores = time_decod.score(X_te,y_te)

dump(train_scores, 'scores/decodable_window/%s-train'%sys.argv[3])
dump(test_scores, 'scores/decodable_window/%s-test'%sys.argv[3])
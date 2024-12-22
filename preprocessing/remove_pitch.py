import io
import re
import pandas as pd
from pydub import AudioSegment
from tqdm import tqdm
import sklearn
import argparse
from pathlib import Path
from sklearn import linear_model, preprocessing
import numpy as np
import amfm_decompy.pYAAPT as pYAAPT
import amfm_decompy.basic_tools as basic

spk_list = ['1272', '174', '2078', '1462', '1673', '1919']
dev_clean_spk = ['1272', '174', '2078', '2086', '2428', '251', '2803', '2902', '3000', '3170', '3752', '422', '5536', '5694', '6241', '6295', '652', '777', '8297', '7976', '1462', '1673', '1919', '1988', '1993', '2035', '2277', '2412', '3081', '3536', '3576', '3853', '5338', '5895', '6313', '6319', '6345', '7850', '84', '8842']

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


def main(args):
    feat_dir, in_dir, out_dir = args.feat_dir, args.in_dir, args.out_dir

    y_train = []
    y_test = []
    feat_train = []
    feat_test = []
    print("loading data for training linear classifiers...")

    for spk in tqdm(dev_clean_spk):
        utt_set = set(ali[ali.spk_id == str(spk)].utt_id.values)
        train = np.random.choice(len(utt_set),int(len(utt_set)/2),replace=False)
        utt_train = np.asarray(list(utt_set))[train]
        for utt in utt_set:
            utt_only = re.search('-([0-9]+)-*',utt).group(1)
            flac = AudioSegment.from_file('../data/LibriSpeech/dev-clean/%s/%s/%s.flac'%(str(spk),utt_only,utt), format='flac')
            stream = io.BytesIO()
            flac.export('tmp.wav', format='wav')
            signal = basic.SignalObj('tmp.wav')
            pitch = pYAAPT.yaapt(signal,frame_space=args.fr)
            feat = np.load('%s/%s/%s/%s.npy'%(feat_dir,str(spk),utt_only,utt))
            pitch_exist = np.where(pitch.samp_values!=0)
            if utt in utt_train:
                y_train.extend(np.log(pitch.samp_values[pitch_exist]))
                feat_train.extend(feat[pitch_exist])
            else:
                y_test.extend(np.log(pitch.samp_values[pitch_exist]))
                feat_test.extend(feat[pitch_exist])


    print("training linear classifiers...")
    regs = []
    pds = []
    feats = []
    projs = []
    feat_factored = feat_train
    for i in range(1):
        reg, pd, feat_factored, proj = regress(feat_factored, y_train)
        regs.append(reg)
        pds.append(pd)
        feats.append(feat_factored)
        projs.append(proj)


    print("factoring out pitch...")
    for spk in tqdm(dev_clean_spk):
        utt_set = set(ali[ali.spk_id == str(spk)].utt_id.values)
        for utt in utt_set:
            utt_only = re.search('-([0-9]+)-*',utt).group(1)
            in_path = in_dir / ('%s/%s/%s.npy'%(str(spk),utt_only,utt))
            feat = np.load(in_path)
            feat -= np.outer(np.dot(feat,pds[0]),pds[0])

            relative_path = in_path.relative_to(in_dir)
            out_path = out_dir / relative_path.with_suffix("")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(out_path, feat)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute and factor out amplitude direction(s)"
    )
    parser.add_argument("feat_dir", type=str)
    parser.add_argument("in_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument('fr', type=float)
    args = parser.parse_args()
    print(args)
    # main(args)
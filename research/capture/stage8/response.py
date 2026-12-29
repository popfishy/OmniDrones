"""Identify a shared preview model from complete M3 development traces."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from research.common.runtime import read,write
from research.capture.stage7.reference import DT


def regressors(reference):
    ticks = np.arange(len(reference))
    acceleration = gaussian_filter1d(reference[:,2,:2],.12/DT,axis=0)
    shifted = [acceleration[(ticks+delay).clip(0,len(reference)-1)] for delay in range(-225,101,25)]
    return np.stack([reference[:,1,:2],*shifted],-1)


def fit(root,output):
    inputs,errors = [],[]
    for base in (8904000,8905000,8906000):
        folders = [folder for folder in sorted((root/'episodes').glob('M3-*')) if read(folder/'config.json')['base']==base]
        folder, = folders
        cfg = read(folder/'config.json')
        if cfg['count']!=18 or cfg['ms']!=2 or cfg['train'] or cfg['domain']!='wide' or cfg['route']=='s-curve':
            raise ValueError('Expected 18 M3 development scenes')
        with np.load(folder/'trace.npz') as archive:
            states,estimates = archive['data'],archive['observer']
        with np.load(folder/'scoring.npz') as archive:
            for slot in range(cfg['count']):
                start = int(archive[f'{slot}-join'])-199
                reference = archive[f'{slot}-reference'][1+start:]
                state = states[start:start+len(reference),slot]
                observed = (estimates[start,slot,0]-.2)/.1
                features = regressors(reference)
                error = .75*state[:,6:8]+.25*state[:,:2]-reference[:,0,:2]
                error *= .6/np.linalg.norm(error,axis=1).clip(.6)[:,None]
                design = np.concatenate((features,features*observed),axis=-1)
                inputs.append(design[::4].reshape(-1,design.shape[-1]))
                errors.append(error[::4].ravel())
    matrix,target = np.concatenate(inputs),np.concatenate(errors)
    weights = np.linalg.solve(matrix.T@matrix+500.*np.eye(matrix.shape[1]),matrix.T@target)
    write(output,dict(source=str(root),weights=weights.reshape(2,-1).tolist(),
                      rms_before=float(np.mean(target**2)**.5),rms_after=float(np.mean((target-matrix@weights)**2)**.5)))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    fit(**vars(parser.parse_args()))

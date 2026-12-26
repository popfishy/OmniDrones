import numpy as np
from scipy.signal import fftconvolve

from research.common.runtime import read


def pair(root, variant, ms=2):
    candidates = []
    for folder in (root/'episodes').glob('empty-figure-eight-*'):
        config = read(folder/'config.json')
        if (config['variant']==variant and config['ms']==ms and config['count']==2 and config['base']==7312300
                and config['method']=='sharing' and not config['review'] and config['attachment_profile']=='D'):
            candidates.append(folder)
    folder, = candidates
    trace = np.load(folder/'trace.npz')['data'][624:,:,:48].astype(float)
    if trace[:,:,30:39].any() or not (folder/'episodes.csv').exists():
        raise ValueError('Braking response requires complete safe development flights')
    trace[:,1,[1,4,40,43]] *= -1.
    error = trace[:,:,:6]-trace[:,:,39:45]
    return dict(np.load(folder/'plan.npz')),error.mean(1)


def changes(root, first, second):
    initial, before = pair(root,first)
    updated, after = pair(root,second)
    for key in initial.keys()-{'correction'}:
        np.testing.assert_array_equal(initial[key],updated[key])
    change = updated['correction']-initial.get('correction',0.)
    return np.pad(change[:,:2],((0,250),(0,0))),after-before


def response(root):
    command, observed = changes(root,'turns','nettrim')
    control, actual = changes(root,'turnbrake','coast')
    clock = np.arange(625)*.008
    pulses = np.exp(-.5*((clock[:,None]-clock[::20])/.135)**2)
    pulses *= np.minimum(clock[:,None]/.4,1.)**2*np.minimum((clock[-1]-clock[:,None])/.4,1.)
    def features(signal):
        effect = fftconvolve(signal[:,:,None],pulses[:,None,:],axes=0)[:len(signal)]*.008
        return np.concatenate((effect,.2*np.gradient(effect,.008,axis=0))).reshape(-1,len(pulses[0]))
    def target(trace):
        return np.concatenate((trace[:,:2],.2*trace[:,3:5])).ravel()
    design = features(command)
    weight = np.linalg.solve(design.T@design+.2*np.eye(design.shape[1]),design.T@target(observed))
    if np.linalg.norm(features(control)@weight-target(actual)) >= np.linalg.norm(target(actual)):
        raise ValueError('No predictive improvement on the separate braking pair')
    return pulses@weight


def braking_correction(root, reference, gain=1.):
    kernel = response(root)
    plan, coarse = pair(root,'coast')
    fine, refined = pair(root,'coast',1)
    for key,value in reference.items():
        np.testing.assert_array_equal(plan[key],value)
    for key,value in plan.items():
        np.testing.assert_array_equal(fine[key],value)
    average = (coarse+refined)/2
    count = len(plan['correction'])
    clock = np.arange(count)*.008
    control = np.exp(-.5*((clock[:,None]-clock[::40])/.22)**2)
    control *= np.clip(np.minimum(clock-plan['durations'][:5].sum(),clock[-1]-clock)/.55,0.,1.)[:,None]**2
    padded = np.pad(control,((0,len(average)-count),(0,0)))
    effect = fftconvolve(padded,kernel[:,None],axes=0)[:len(average)]*.008
    rate = np.gradient(effect,.008,axis=0)
    design = np.vstack((effect,.6*rate[-125:],.24*control))
    objective = np.vstack((average[:,:2],.6*average[-125:,3:5],np.zeros((count,2))))
    weights = np.linalg.lstsq(design,-objective,rcond=None)[0]
    correction = plan['correction'].copy()
    correction[:,:2] += gain*(control@weights)
    return correction

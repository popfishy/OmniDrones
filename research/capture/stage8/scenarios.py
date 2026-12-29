import numpy as np
from research.capture.stage7.reference import scenario, measurement, DT
from research.transport.payload_cases import draw_payload


ROUTES = ('line', 'paper-circle', 'spatial', 'figure-eight', 's-curve')
DOMAINS = ('original', 'nominal', 'empty', 'low', 'wide', 'distance', 'speed', 'height', 'occlusion', 'boundary')


def frame(angle):
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[cosine, sine, 0.], [-sine, cosine, 0.], [0., 0., 1.]])


def draw(identifier, index, domain, training=False):
    rng = np.random.default_rng(identifier + 43000000)
    legacy = domain in ('original', 'nominal', 'empty', 'low')
    if legacy:
        task = {'original':'generalization', 'low':'nominal'}.get(domain, domain)
        case = scenario(identifier, task)
        if domain=='original' and (identifier%10000!=index or training):
            payload = draw_payload(identifier,index+9 if training else index)
            case.update(payload,offset=[0.,0.])
        case.update(yaw=0., speed=2. if domain == 'low' else 4.97, physics=[1.] * 5,
                    sensors=[.01, .04, .002, 2, 0., .02, 0., 0], bias=[0.] * 3, attitude=[[0.] * 3] * 4)
    else:
        group = index % 9
        if training and index % 20 in (11, 12, 13, 14):
            group = (6, 2, 5, 6)[index % 20 - 11]
        case = draw_payload(identifier, group + 9 if training else index)
        yaw = rng.uniform(-np.pi, np.pi)
        radius = 1.5 if domain == 'distance' else 1.
        center = [*rng.uniform(-radius, radius, 2), rng.uniform(2.8, 3.6) if domain=='height' else rng.uniform(2.9, 3.5)]
        distance = rng.uniform(9.,13.)
        if domain == 'distance':
            distance = rng.uniform(8.,9.) if index%2 else rng.uniform(13.,15.)
        lateral = .75 if domain=='distance' else .5
        start = center + np.array([-distance,rng.uniform(-lateral,lateral),0.]) @ frame(yaw)
        start[2] = 2.56 + rng.uniform(-1,1)*(.35 if domain=='height' else .25)
        offsets = rng.uniform(-1,1,4)
        span = rng.uniform(.10,.15) if domain=='height' else rng.uniform(0,.10)
        height = (offsets-offsets.mean())*span/np.ptp(offsets)
        speed = rng.uniform(5.30,5.50) if domain=='speed' else rng.uniform(4.85,5.30)
        factors = np.array([.10,.10,.15,.03,.05])
        perturb = rng.choice([-1,1],5) if domain=='boundary' else rng.uniform(-1,1,5)
        occluded = domain=='occlusion' or (training and index%20 in (15,16)) or rng.random()<.15
        sensors = [rng.uniform(.005,.020),rng.uniform(.024,.08),rng.uniform(.001,.004),int(rng.integers(1,5)),
                   rng.uniform(0,.02),rng.uniform(.01,.08),rng.uniform(0,.05),int(rng.integers(5,16)) if occluded else 0]
        bias = .03 if domain=='occlusion' else .015
        if domain=='occlusion':
            sensors[7] = 30
        case.update(center=np.asarray(center).tolist(), start=start.tolist(), height=height.tolist(), offset=[0.,0.],
                    speed=speed, yaw=yaw, physics=(1+factors*perturb).tolist(), sensors=sensors,
                    bias=rng.uniform(-bias,bias,3).tolist(),attitude=np.deg2rad(rng.uniform(-1,1,(4,3))).tolist())
    case['domain'] = domain
    case['legacy'] = legacy
    return case


def target_stream(case, length):
    if case['legacy']:
        estimate = measurement(case,'none')
        if case['domain']=='empty':
            estimate[1] = 0.
        return np.tile(estimate,(length,1)),np.full(length,.04)
    rng = np.random.default_rng(case['id']+620000)
    noise, delay, _, _, _, _, drop, outage = case['sensors']
    times = np.arange(0., length*DT, .02)
    valid = np.random.default_rng(case['id']+620001).random(len(times)) >= drop
    if outage:
        valid &= np.abs(times-2.94) > .004*outage
    times = times[valid]
    observations = rng.normal(case['center'],noise,(len(times),3)) + case['bias']
    end = np.searchsorted(times+delay,np.arange(length)*DT+1e-10,side='right')
    begin = np.maximum(0,end-20)
    sums = np.vstack((np.zeros(3),observations.cumsum(0)))
    means = (sums[end]-sums[begin])/np.maximum(end-begin,1)[:,None]
    age = np.where(end>0,np.arange(length)*DT-times[np.maximum(0,end-1)],np.inf)
    return means,age

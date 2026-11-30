"""Selectable analytic model mix3nofil-v2 (trained WITHOUT filaments, smoothed low-z targets, guard rise tolerance 0.1; not the default). Independent source goldens (from the training-side emulator, learning/verify_mix3nofil_flumen.py), API and N10."""
import hashlib,json,math
from pathlib import Path
import numpy as np
import pytest
import flumen
from flumen.model import load_analytic_model

ROOT=Path(__file__).resolve().parents[1]
CKPT=ROOT/'model/checkpoints/analytic_mix3nofil_v2'
GOLD=json.loads((Path(__file__).parent/'analytic_mix3nofil_v2_goldens.json').read_text())

@pytest.fixture(scope='module')
def model():return load_analytic_model(version='mix3nofil-v2')

def test_mix3nofil_v2_safe_checkpoint_manifest(model):
    assert model.version=='mix3nofil-v2' and model.seeds==tuple(range(8))
    assert model.guard=='current' and model.rise_tol==0.1
    meta=json.loads((CKPT/'meta.json').read_text())
    assert meta['mixing_precision']=='source-float32' and len(meta['seeds'])==8
    assert 'train-only' in meta['description'] and meta['version']=='mix3nofil-v2' and meta['chain']=='-fil' and meta['default'] is False
    lines=(CKPT/'MANIFEST.sha256').read_text().splitlines()
    assert len(lines)==10
    for line in lines:
        h,name=line.split();assert hashlib.sha256((CKPT/name).read_bytes()).hexdigest()==h

@pytest.mark.parametrize('row',GOLD['pdf'])
def test_mix3nofil_v2_source_goldens(model,row):
    result=model.log_prob_lnmu(row['x'],row['params'])
    assert np.allclose(result,row['source_logpdf'],rtol=0,atol=2e-5)

@pytest.mark.parametrize('z',[.2,.8184,3.])
def test_mix3nofil_v2_planes_normalization_and_cutoff(model,z):
    p=[z,.674,.315,.811,.0493,.965,3402.,0.,-1.,0.];c=model.prepare(p)
    ua=math.log((16-c['m'])/c['s']-c['yb']+.2)
    x=c['m']+c['s']*(np.exp(np.linspace(math.log(1e-9),ua,80001))+c['yb']-.2)
    ps,pi=model.pdf_lnmu(x,p,'source'),model.pdf_lnmu(x,p,'image')
    assert np.trapezoid(ps,x)+.5*ps[-1]==pytest.approx(1.,abs=2e-3)
    assert np.trapezoid(pi,x)+pi[-1]==pytest.approx(1.,abs=2e-3)
    assert model.pdf_lnmu(c['cut']-1e-8,p)==0.
    assert np.allclose(model.pdf_mu(np.exp(x[::100]),p),ps[::100]/np.exp(x[::100]),rtol=1e-5,atol=1e-12)

@pytest.mark.parametrize('row',GOLD['n10'])
def test_mix3nofil_v2_sigma8_fisher_source_goldens(model,row):
    base=[.70,.25,.95,.045,.96,3400.,0.,-.85,-.2]
    a=np.linspace(-.12,.12,9);x=np.arange(-3.,9.,.00025)
    p=[]
    for aa in a:
        prm=[row['z'],*base];prm[3]=base[2]*np.exp(aa);p.append(model.pdf_lnmu(x,prm))
    p=np.array(p);nfft=1<<int(np.ceil(np.log2(2*len(x))))
    f=np.fft.rfftfreq(nfft,x[1]-x[0]);ft=np.fft.rfft(p,nfft,axis=1)
    weights=np.polynomial.polynomial.polyfit(a,np.eye(9),3)[1];n10=[]
    for e in GOLD['eps']:
        q=np.maximum(np.fft.irfft(ft*np.exp(-.5*(2*np.pi*f*2*e)**2),nfft,axis=1)[:,:len(x)],0)
        q/=np.trapezoid(q,x,axis=1)[:,None];mask=(q>1e-300).all(0)&(q[4]>1e-12)
        g=weights@np.log(q[:,mask]);n10.append(100/np.trapezoid(q[4,mask]*g*g,x[mask]))
    assert np.allclose(n10,row['source_N10'],rtol=2e-5,atol=0)

def test_mix3nofil_v2_selectable_and_not_default(model):
    default = load_analytic_model()
    assert default.version == 'analytic' and flumen.get_model().version == 'analytic'
    p = [1., .674, .315, .811, .0493, .965, 3402., 0., -1., 0.]
    x = np.linspace(-.08, .3, 200)
    assert not np.allclose(default.pdf_lnmu(x, p), model.pdf_lnmu(x, p))


@pytest.mark.parametrize('params,lo,hi',[
    ([0.219537,0.5632,0.359394,0.532935,0.035537,0.94916,3474.494968,0.029283,-1.40809,0.426215],185.,225.),   # validation id 4041: v1 drew a plateau (peak 115)
    ([0.278625,0.738007,0.417119,1.247232,0.04503,0.975042,3309.6273,-0.130388,0.002153,-0.677616],165.,205.)])  # validation id 4226: v1 drew a ramp (peak 108)
def test_mix3nofil_v2_left_guard_does_not_flatten_steep_wall(model,params,lo,hi):
    c=model.prepare(params);x=np.linspace(c['cut']+1e-6,c['m']+8*c['s'],40001)
    p=model.pdf_lnmu(x,params)
    assert lo<p.max()<hi
    assert model.pdf_lnmu(c['cut']-1e-8,params)==0.

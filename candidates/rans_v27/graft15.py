import struct
import numpy as np
import cmgap as G
import wpass15 as WP
FLAGS = ('team', 'tctx', 'ref', 'corr', 'famref', 'knn')

def pack_header(cfg):
    assert not (cfg.get('ref') or cfg.get('famref') or cfg.get('knn'))
    fl = sum((1 << i for i, k in enumerate(FLAGS) if (cfg.get(k) if k != 'corr' else cfg.get('corr') is not None)))
    out = struct.pack('<B', fl)
    if cfg.get('corr') is not None:
        out += struct.pack('<11h', *[int(v) for v in list(cfg['corr']['bmu']) + list(cfg['corr']['br'])])
    return out

def unpack_header(data, off):
    fl = data[off]
    off += 1
    cfg = {k: bool(fl >> i & 1) for i, k in enumerate(FLAGS)}
    if cfg['ref'] or cfg['famref'] or cfg['knn']:
        raise ValueError('flux avec référence externe : non pris en charge par rans_v16')
    if cfg['corr']:
        v = struct.unpack_from('<11h', data, off)
        off += 22
        cfg['corr'] = dict(bmu=list(v[:6]), br=list(v[6:]))
    else:
        cfg['corr'] = None
    return (cfg, off)

def configure(cfg, F):
    WP.TEAM = WP.CORR = None
    WP.FLOU = None
    if cfg.get('team'):
        fam = F['role256']
        g = cfg.get('types')
        if g is not None:
            fam = np.where(g >= 0, g, int(g.max(initial=-1)) + 1 + np.asarray(fam, np.int64))
        WP.TEAM = dict(fam=fam, ctx=bool(cfg.get('tctx')), cfam=fam if g is not None else None)
        if g is not None and (np.asarray(g) >= 0).any():
            WP.FLOU = dict(typ=np.asarray(g, np.int64), mode=WP.FLOU_MODE)
    if cfg.get('corr') is not None:
        WP.CORR = dict(cfg['corr'])
    WP.C78 = cfg.get('c78')

def job_weights15(N, E, pre, post, ws, tw, groups, wf, coef, nbp, cfg):
    import wfeat
    G.TWIN = True
    G.MODE = 'xor'
    G.TWMAP = tw
    G.EXTRA = list(groups)
    G.FEAT = wfeat.compute(G.EXTRA, N, pre, post, wf, coef) if G.EXTRA else None
    G.NB = G.nb_setup(nbp, G.FEAT) if nbp is not None else None
    configure(cfg, G.FEAT)
    ac = G.LaneAC()
    WP.weight_pass(N, E, pre, post, ac, ws_true=ws)
    return ac.finish()

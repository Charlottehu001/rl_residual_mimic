"""Write perception/mv/mano_static.npz from a MANO model file that you downloaded yourself.

The file holds two fixed tables of the MANO hand model (joint regressor, 16 x 778, and the bone
with the largest skinning weight per vertex, 778). They are derived from the MANO model, whose
licence does not allow redistribution, so the file is not part of this repository.

    1. register at https://mano.is.tue.mpg.de and download the model (mano_v1_2.zip)
    2. put MANO_RIGHT.pkl at tools/mano/MANO_RIGHT.pkl
    3. python perception/mv/make_mano_static.py
"""
import argparse
import pickle
import sys
import types
from pathlib import Path

import numpy as np


class _Ch:
    """Stand-in for chumpy arrays inside the MANO pickle (chumpy itself is not needed)."""

    def __setstate__(self, state):
        self.__dict__.update(state)

    def array(self):
        return np.asarray(self.__dict__.get('x', self.__dict__.get('a')))


def _load(path):
    for name in ('chumpy', 'chumpy.ch', 'chumpy.ch_ops', 'chumpy.reordering', 'chumpy.utils', 'chumpy.logic'):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__getattr__ = lambda _attr: _Ch
            sys.modules[name] = mod
    with open(path, 'rb') as f:
        return pickle.load(f, encoding='latin1')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mano', default='tools/mano/MANO_RIGHT.pkl')
    ap.add_argument('--out', default='perception/mv/mano_static.npz')
    args = ap.parse_args()
    if not Path(args.mano).exists():
        sys.exit(f'{args.mano} not found. Download the MANO model from https://mano.is.tue.mpg.de (registration required).')
    m = _load(args.mano)
    J = m['J_regressor']
    J = (J.toarray() if hasattr(J, 'toarray') else np.asarray(J)).astype(np.float32)
    w = m['weights']
    w = w.array() if isinstance(w, _Ch) else np.asarray(w)
    assert J.shape == (16, 778) and w.shape == (778, 16), (J.shape, w.shape)
    np.savez(args.out, J_regressor=J, vertex_bone=w.argmax(1).astype(np.int16))
    print('wrote', args.out)


if __name__ == '__main__':
    main()

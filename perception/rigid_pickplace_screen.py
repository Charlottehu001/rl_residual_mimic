"""Bounded RGB-only screening for diverse rigid pick/place demonstrations."""
import argparse
from pathlib import Path
import perception.grasp_candidate_screen as screen

DEST=Path('artifacts/rgb_only/rigid_pickplace_v1')
CLIPS=['001850','001851','001852','001856','001887','001888','001889',
       '002197','002198','002200','002348','002349','002351']


def main():
    p=argparse.ArgumentParser();p.add_argument('--clips',nargs='+',default=CLIPS)
    p.add_argument('--full',action='store_true');args=p.parse_args()
    screen.OUT=DEST
    for number in args.clips:
        if number not in CLIPS:raise ValueError('Outside fixed local screening list')
        screen.run('hot3d_clip-'+number,'hot3d',Path('tools/hot3d_data')/f'clip-{number}.tar',full=args.full)


if __name__=='__main__':main()

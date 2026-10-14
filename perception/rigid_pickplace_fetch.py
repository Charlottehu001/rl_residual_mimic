"""Four bounded additional RGB clips; no annotation payload is decoded."""
import json
import subprocess
from pathlib import Path
import perception.grasp_candidate_screen as screen

IDS=['002201','002202','002352','002353']
ROOT=Path('artifacts/rgb_only/rigid_pickplace_v1')


def main():
    downloads=ROOT/'downloads';downloads.mkdir(exist_ok=True)
    screen.OUT=ROOT
    for number in IDS:
        dest=downloads/f'clip-{number}.tar'
        url=f'https://huggingface.co/datasets/bop-benchmark/hot3d/resolve/main/train_aria/clip-{number}.tar'
        if not dest.exists():
            partial=dest.with_suffix('.part')
            if partial.exists():raise ValueError('Partial download exists; inspect before retry')
            subprocess.run(['curl','-fL','--retry','1','--max-time','180','--max-filesize','402653184',
                            '-o',str(partial),url],check=True)
            partial.rename(dest)
            dest.with_suffix('.download.json').write_text(json.dumps({'url':url,'bytes':dest.stat().st_size,
                'selection':'four fixed next-number clips after visually screened scenes; continuity NOT assumed',
                'annotation_payloads_decoded':False},indent=2))
        screen.run('hot3d_clip-'+number,'hot3d',dest)


if __name__=='__main__':main()

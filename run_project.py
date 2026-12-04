"""One command to reproduce data, fitting, full MDP, and all comparisons."""
from pathlib import Path
import argparse
from research import load_data
from context import build_context
from measure_ft_rebound import measure
from full_model import main

def run(data_dir='data',output='results',episodes=300000):
    Path(output).mkdir(parents=True,exist_ok=True)
    load_data(data_dir,output)
    build_context(data_dir,output)
    import hashlib,json
    manifest=[{'file':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(Path(data_dir).glob('*.tar.xz'))]
    (Path(output)/'data_manifest.json').write_text(json.dumps(manifest,indent=2))
    measure(data_dir,output)
    result=main(data_dir,output,episodes)
    from render_results import run as render
    render(output)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data-dir',default='data');p.add_argument('--output',default='results');p.add_argument('--episodes',type=int,default=300000);a=p.parse_args();run(a.data_dir,a.output,a.episodes)

import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from led_rl.torch_ppo import TorchPPO
from led_rl.tensor_eval import evaluate_fixed

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',default='artifacts/collect_all_run/best.pt')
    p.add_argument('--device',default='cuda');p.add_argument('--episodes',type=int,default=2000)
    p.add_argument('--seed',type=int,default=20261117);p.add_argument('--output',default='artifacts/evaluation_gpu_fast.json')
    a=p.parse_args()
    if a.episodes<=0:p.error('episodes must be positive')
    model=TorchPPO.load(a.model,a.device);result=evaluate_fixed(model,a.episodes,a.seed)
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    Path(a.output).write_text(json.dumps(result,indent=2),encoding='utf-8');print(result)

if __name__=='__main__':main()

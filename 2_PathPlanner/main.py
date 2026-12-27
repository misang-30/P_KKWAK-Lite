import argparse
import json
from pathlib import Path
from path_planner import PathPlanner, ROOT

def main():
    parser = argparse.ArgumentParser(description='Run original KKWAK PPO policy offline')
    parser.add_argument('--map', type=Path, default=ROOT/'tests/sample_map.json')
    parser.add_argument('--output', type=Path, default=ROOT/'output/planned_route.json')
    parser.add_argument('--config', type=Path, default=ROOT/'config/planner.json')
    args = parser.parse_args()
    data = json.loads(args.map.read_text(encoding='utf-8'))
    result = PathPlanner(args.config).plan(data['matrix'], data['start'], data.get('direction', 0))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()

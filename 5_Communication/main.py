import argparse,json,os
from communication import Communication
from core.command_contract import limit_angles,NEUTRAL
p=argparse.ArgumentParser(description='Read-only status or offline action conversion; never arms motors')
p.add_argument('--mode',choices=['usb','wifi']); p.add_argument('--port'); p.add_argument('--host',default='192.168.4.1'); p.add_argument('--action'); a=p.parse_args()
if a.action:
    with open(a.action) as f: action=json.load(f)['normalized_action']
    print(json.dumps({'target_deg':limit_angles(action,NEUTRAL,0).tolist(),'sent':False}))
elif a.mode:
    key=bytes.fromhex(os.environ['KKWAK_WIFI_KEY']) if a.mode=='wifi' else None
    c=Communication(a.mode,port=a.port,host=a.host,key=key).connect()
    try: print(json.dumps(c.get_status(),ensure_ascii=False,indent=2))
    finally: c.disconnect()
else: p.print_help()

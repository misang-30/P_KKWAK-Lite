#pragma once
// 꽥꽥이 펌웨어 버전. tools/build_firmware.py 가 이 줄을 읽어 firmware/bin/manifest.json 에 적고,
// 대시보드는 로봇이 알려 주는 버전(/api/status 의 "fw")과 비교해 업데이트가 필요한지 보여 줍니다.
// 펌웨어를 고칠 때마다 올립니다 (날짜.순번).
// 2026.11.19.2: 걷기 감시 추가 (/cmd?go=…&ttl=ms, /api/status 의 goWatch · goWatchTrips)
// 2026.11.19.3: 핫스팟 고정 IP 계산을 MAC 2바이트로 (끝 바이트가 같은 로봇끼리 IP 가 겹치던 문제)
// 2026.11.28.1: RAM-only /cmd speed=10..100 adaptive gait scaling
#define KKWAK_FW_VERSION "2026.12.14.1"

# tools/structure_map — `structure_now.tldr` 를 만드는 스크립트

`structure_now.tldr` 는 손으로 그린 파일이 아니라 `make_structure.js` 가 만든다.
구조(노드, 토픽, 폴더, 실행 명령)가 바뀌면 이 스크립트의 해당 줄을 고치고 다시 만든다.

| 파일 | 역할 |
|---|---|
| `make_structure.js` | 그림 5 개(노드·토픽 그래프, 폴더, 명령 경로, 실행, 시뮬레이션 흐름)의 내용 전부 |
| `check/check.js` | 만든 파일이 최신 tldraw 에서 열리는지 검사 |

Node.js 가 있는 곳에서 (WSL 에는 없어도 된다. Windows 에서 실행해도 같다):

```
cd tools/structure_map        && npm install     # @tldraw/tlschema 3.8.1 (파일 형식. 3.15 는 글상자 형식이 달라 실패한다: package.json 에 고정)
cd tools/structure_map/check  && npm install     # @tldraw/tlschema 5.x (열림 검사)
node tools/structure_map/make_structure.js structure_now.tldr
node tools/structure_map/check/check.js   structure_now.tldr
```

`node_modules/` 는 저장하지 않는다.

# ATMOS Studio: 원자 및 체적 데이터를 위한 스키마 검증 기반 동기화 OpenGL 3.3 및 Blender Cycles 시각화

이휘열, 강준희*

*부산대학교 나노에너지공학과 데이터인텔리전스 연구실, 부산 46241, 대한민국*

*E-mail: j.kang@pusan.ac.kr*

**초록:** 계산화학과 재료 모델링에서는 대규모 원자 궤적의 대화형 탐색과 함께 배위 다면체, 전자 밀도차 체적 데이터, 원자별 힘 벡터의 경로 추적(path-traced) 렌더링이 일상적으로 요구된다. 그러나 대화형 OpenGL 뷰어와 오프라인 레이트레이싱 스크립트는 대개 별도 도구로 분리되어 있어, 카메라 구도 불일치, 미검증 스타일 파라미터, 렌더러 내장 파이썬 환경의 패키지 충돌을 유발한다. ATMOS Studio v1.0.0은 Windows 10/11 및 macOS 환경에서 PySide6 기반 OpenGL 3.3 뷰포트와 상주형 헤드리스(headless) Blender Cycles 데몬을 결합한 오픈소스 워크스페이스이며, Linux CI에서 검증된 무-Qt 헤드리스 파이썬 패키지를 함께 제공한다(MIT 라이선스, Blender 런타임 모듈은 MIT 또는 GPL-3.0-or-later 이중 라이선스). 스타일과 카메라 설정은 외부 의존성이 없는 즉시 실패 검증기(`atmos validate`)가 강제하는 닫힌 `style.v1` 및 `view.v1` JSON 스키마를 따른다. 원자별 화살표 생성과 벡터화 Lorensen-Cline Marching Cubes는 순수 NumPy로 구현되어 Blender 5.2.3 LTS 내부에서도 `ase`, `PySide6`, `scikit-image` 없이 동일하게 실행된다. 비공백 정합성 시나리오 16종에서 OpenGL 3.3과 Cycles는 실루엣 `IoU` 0.9732에서 0.9981, 무게중심 오차 0.01에서 0.40 px(최대 0.4001 px)로 기하학적으로 일치했으며, 17번째 근평면 클리핑 테스트에서도 양 엔진 모두 0픽셀 제거로 합치했다. 해시 고정 워크스테이션 벤치마크에서 ATMOS는 Cu 108,000원자(결합 626,580개) 궤도 드래그 시 415.11 FPS를 유지하고, 150^3 격자 메시를 54.22에서 186.35 ms에 추출하며, 연속 Cycles 카메라 회전 속도를 15.52× 향상시켰다(256.01 ms 대 콜드 CLI 3,973.64 ms, n = 3 세션 기준 15.06×에서 15.85×). 상용 GUI 의존성 없는 자동화 에이전트 워크플로를 위해 ATMOS는 헤드리스 `atmos look --auto --check` 2×2 물리 주석 컨택트 시트(중앙값 104.42 ms), 6개 선언형 도구(`3,626` 바이트, 약 `906` 스키마 토큰, 오타 자동 제안 포함 1줄 `atmos_patch`, `atmos_inspect`의 시맨틱 배위수 및 결함 쿼리, 고정 카메라 다중 패널 그림 합성 도구 `atmos_compose` 포함)를 제공하는 무의존성 `atmos mcp` 서버, 그리고 뷰포트 오버레이 방해 없이 동작하는 AI 주도 Studio Agent 패널(로컬 구조 진단 칩, 대화형 Guide Me 제안 카드, 참조 그림 스타일 복제, 단일 실행 취소 지원 3라운드 Auto-Director 시각 자가 검증, 길이 제한 연구 프로필 메모리 및 로컬 선호도 학습, 양방향 `@sel` 및 `atmos watch` 동기화)을 탑재했다. 사전 등록된 144회 에이전트 벤치마크에서 `gemini-3.1-flash-lite`에 ATMOS 시각 루프를 결합하면 구조 결함 검출 F1이 `0.500`(명령형 문서 + 원본 PNG)에서 `1.000`(정상 구조 오탐률 `0.0%`)으로 상승하면서 실측 API 토큰을 `3.06×` 절감했고(`3,131` 대 `9,591`), 논문 그림 합성에서도 `4/4` 통과율과 함께 토큰을 `2.47×` 줄였다(`3,242` 대 `7,997`). 주요 한계로는 단일 워크스테이션 벤치마크, Windows 및 macOS 데스크톱 GUI CI 범위(Linux CI는 헤드리스 CLI 및 MCP 검증), 광도 셰이딩을 제외한 실루엣 및 무게중심 정합성 검증, 에이전트 벤치마크 내 프론티어 모델의 부분적 쿼터 제한이 있다.

---

## 서론

계산화학과 재료과학에서 원자 구조는 일반적으로 실시간 뷰어에서 대화형으로 분석한 뒤, 논문 그림 제작을 위해 오프라인 레이트레이서에서 다시 렌더링한다. Atomic Simulation Environment(ASE)^[1]와 `pymatgen`^[2] 같은 스크립팅 라이브러리는 밀도범함수이론(DFT)과 머신러닝 원자간 포텐셜(MLIP)의 구조 조작과 출력 파싱을 담당한다. VESTA 3,^[3] OVITO,^[4] Avogadro,^[5] VMD,^[6] UCSF ChimeraX,^[7] Jmol,^[8] PyMOL^[9] 등의 대화형 데스크톱 뷰어는 결정, 체적 격자, 궤적의 하드웨어 가속 탐색을 제공하며, 경로 추적 렌더링은 Blender Cycles^[10]와 이를 연동하는 MolecularNodes^[11] 및 Beautiful Atoms(`batoms`)^[12] 애드온에 의존하는 경우가 많다.

대화형 탐색과 오프라인 경로 추적을 분리하면 실무적으로 세 가지 문제가 발생한다. 첫째, 프로그램 간 시점을 수동으로 재현할 때 직교 투영 배율, 원근 초점 거리, 피사계 심도(DoF) 오프셋이 어긋나기 쉽다. 둘째, 명령형(imperative) 파이썬 렌더링 스크립트는 형상 추출, 카메라 좌표, 재질 파라미터를 스키마 검사 없이 뒤섞어 저장하므로 수정 시 프리셋이 쉽게 깨진다. 셋째, Blender(Blender 5.2.3 LTS의 Python 3.13.13) 같은 렌더러 내장 파이썬 인터프리터에는 `ase`, `PySide6`, `scikit-image`가 포함되어 있지 않다. Blender 사용자 환경에 `pip`으로 패키지를 설치할 수는 있으나, PyPI `batoms`(2.4.0.1)가 Blender 5.2.3 LTS에서 임포트에 실패하는 사례처럼 컴파일 의존성은 인터프리터 업그레이드에 취약하다.

ATMOS Studio v1.0.0(`atmos-studio`)은 닫힌 `style.v1` 및 `view.v1` JSON 스키마를 매개로 PySide6 OpenGL 3.3 뷰포트와 상주형 헤드리스 Blender Cycles 데몬을 결합하고, 순수 NumPy^[13] 기반 벡터 및 Marching Cubes 커널을 Windows 10/11과 macOS의 시스템 파이썬 및 Blender 내장 파이썬에서 동일하게 실행함으로써 이 문제를 해결한다. 최근 자율 코딩 에이전트가 Model Context Protocol(`MCP`)^[14]을 통해 DFT 및 MLIP 구조를 직접 점검하는 흐름이 확산되고 있으나, `ovito-mcp`^[15] 같은 기존 연동은 상용 OVITO Pro GUI 세션과 약 180 MB 규모의 로컬 문서 인덱스, 명령형 파이썬 스크립트 생성 및 무주석 스크린샷에 의존한다. ATMOS는 이에 대한 오픈소스 대안으로, 결정론적 주기 경계 조건(`PBC`) 물리 오버레이가 결합된 헤드리스 `atmos look --auto --check` 컨택트 시트와 간결한 선언형 스키마 기반 무의존성 `atmos mcp` stdio 서버를 제공한다. 표 1은 ATMOS v1.0.0과 주요 원자 및 Blender 기반 시각화 패키지의 기능을 비교한다.

**표 1. ATMOS Studio v1.0.0과 주요 원자 시각화 패키지의 기능 비교**

| 도구 | 대화형 GPU | 경로 추적 | 뷰포트-레이트레이서 정합성 | 검증 스키마 | `.cube` / `CHGCAR` | 3D 벡터 | 배위 다면체 | 헤드리스 CLI | 에이전트 / MCP | 라이선스 |
|---|---|---|---|---|---|---|---|---|---|---|
| ATMOS v1.0.0 | OpenGL 3.3 | Blender Cycles (GPU/CPU) | 검증됨 (`IoU >= 0.97`) | 닫힌 JSON v1.0 (`atmos validate`) | 지원 (순수 NumPy) | 지원 (GL + Cycles) | 지원 (베벨 + 모서리) | 지원 (`atmos`) | 헤드리스 `atmos mcp` + `atmos look` (MIT) | MIT / MIT 또는 GPL-3.0 |
| VESTA 3^[3] | OpenGL | 외부 POV-Ray 내보내기 | 수동 내보내기 | `.vesta` 세션 (미검증) | 지원 | 지원 | 지원 | 제한적 | 없음 | 프리웨어 (비공개) |
| OVITO^[4] | OpenGL | Tachyon (CPU) / OSPRay | 통합 뷰포트 카메라 | Python API 상태 | 격자 / 복셀 메시 | 지원 | 배위 / 보로노이 | 지원 (Python) | `ovito-mcp`^[15] (Pro GUI + 180 MB RAG) | GPL-3.0 (Basic) / 상용 (Pro) |
| VMD^[6] | OpenGL | Tachyon / TachyonL-OptiX | 통합 카메라 행렬 | Tcl / Python 스크립트 | 지원 | 속도 / 사용자 화살표 | 기본 결정 다면체 없음 | 지원 (`-dispdev text`) | 없음 | UIUC 오픈소스 |
| ChimeraX^[7] | OpenGL | 내장 / 외부 | 통합 카메라 | `.cxc` 명령 스크립트 | `.cube` / MRC / DX | BILD 화살표 | 분자 중심 | 지원 (`--nogui`) | 없음 | 학술 무료 / 상용 |
| MolecularNodes^[11] | Blender 뷰포트 | Blender Cycles / EEVEE | 네이티브 Blender 카메라 | Blender 노드 트리 | MRC / 밀도 격자 | 속성 기반 (GN) | Geometry Nodes 커스텀 | Blender `--background` | 없음 | GPL-3.0 |
| `batoms`^[12] | Blender 뷰포트 | Blender Cycles / EEVEE | 네이티브 Blender 카메라 | Python / Blender 속성 | `.cube` / `CHGCAR` | 벡터 속성 | 지원 (Blender 메시) | Blender `--background` | 없음 | GPL-3.0 |

## 아키텍처 및 구현

### 4단계 파이프라인과 Blender 파이썬 독립성

그림 1은 ATMOS v1.0.0의 4단계 파이프라인을 보여준다. 1단계에서 `atmos_studio/convert.py`는 ASE를 통해 구조와 궤적(`CIF`, `POSCAR`/`CONTCAR`, `EXTXYZ`, `LAMMPS` 데이터)을 읽고, Gaussian `.cube` 및 VASP 체적 파일(`CHGCAR`, `AECCAR*`, `LOCPOT`, `ELFCAR`)을 파싱한다. 2단계에서는 `atmos_studio/core/`의 경량 모듈(`schema.py`, `vectors.py`, `isosurface.py`, `measurements.py`, `preview_worker.py`, `history.py`, `agent_client.py`)이 `ase`, `PySide6`, `scikit-image` 임포트 없이 검증된 `style.v1`과 `view.v1` 계약 및 중립 장면 표현을 직렬화한다. 3단계에서 `ViewportScene`(`viewport3d.py`)과 `AtomicGLViewport`(`qt_gui/gl_viewport.py`)은 상주형 프로세스 간 통신(IPC) 데몬(`--preview-server`)을 통해 Blender 4.x/5.x Cycles의 `scene_builder.py`(`Principled BSDF`, 3점 스튜디오 조명, `AgX` 톤 매핑, 물리 기반 피사계 심도 `DoF`)와 동기화된다. 4단계에서 사용자는 데스크톱 GUI, `atmos` 명령줄 인터페이스(`CLI`), Blender N-패널 애드온, 또는 `SKILL.md`를 공유하는 선택형 Studio Agent에서 동일한 장면을 제어한다. `atmos_studio/core/`와 `scene_builder.py`의 모든 수치 연산이 파이썬 표준 라이브러리와 NumPy만 사용하므로, Blender 내장 파이썬에서도 별도 패키지 설치 없이 스키마 검증, 화살표 생성, 등치면 메시 추출이 동작한다.

**그림 1.** ATMOS Studio v1.0.0 4단계 아키텍처. ASE 구조 파싱 및 순수 NumPy 체적 추출(1단계)이 닫힌 `style.v1`/`view.v1` JSON 계약과 중립 장면 표현(2단계)을 거쳐 동기화된 OpenGL 3.3 및 Blender 5.2.3 LTS Cycles 엔진(3단계)과 데스크톱 GUI, 헤드리스 CLI, Blender 애드온, Studio Agent 인터페이스(4단계)로 연결된다.

### OpenGL 3.3 뷰포트 최적화 및 기하학적 정합성

`AtomicGLViewport`는 원자와 결합을 GPU 2차 곡면 레이캐스트 구 및 원기둥 임포스터(impostor)^[16,17]로 렌더링하며, 여기에 `4×` 멀티샘플 안티앨리어싱(`MSAA`)과 분자 엣지 큐잉(edge-cueing) 기법^[18]에서 착안한 화면 공간 법선 기반 테두리 감쇠를 결합한다. 대규모 초격자에서도 대화형 프레임 속도를 유지하기 위해 `ViewportScene`은 원소 및 Wyckoff 사이트 색상 테이블(`atom_rgb_f32`)을 캐싱하고, `scipy.spatial.cKDTree`^[19] 이웃 탐색(Blender 내부처럼 SciPy가 없을 때는 순수 NumPy 희소 `searchsorted` 셀 리스트로 대체)으로 결합 인스턴스를 벡터화 패킹하며, 단조 증가 카운터 `_radii_ver`와 `_colors_ver`를 추적한다. 주기 경계 결합은 직교 셀 전용 `cKDTree(..., boxsize=...)`가 적용되지 않는 일반 삼사정계(triclinic) 셀까지 지원하도록 생성된 경계 고스트(ghost) 원자의 데카르트 좌표에서 계산한다.

GPU 측에서 `AtomicGLViewport`는 세분화된 `mark_dirty(atoms, bonds, lines, poly, glows)` 플래그를 관리하고 `1.25×` 용량 확장 정책으로 정점 버퍼 객체(VBO)를 `glBufferSubData`로 제자리 갱신한다. 마우스 드래그 중 반투명 깊이 정렬은 시선 벡터 내적이 `0.990` 미만으로 변할 때만 갱신하며, `원자 > 20,000`과 `결합 > 50,000` 조건이 동시에 충족되면 적응형 상세도(`LOD`) 모드가 결합 원기둥을 단순화했다가 마우스 버튼을 놓는 즉시 정확한 정렬과 전체 원기둥을 복원한다.

OpenGL 3.3과 Cycles 사이의 기하학적 정합성은 공유 경계 및 투영 수학으로 보장한다. `ViewportScene._framing_points()`와 `scene_builder.compute_framing_points()`는 원자 구가 숨겨진 경우(`show_atoms=false`)에도 원자, 다면체, 체적 메시에 걸쳐 동일한 월드 좌표 경계를 산출하며, `ORTHO`와 `PERSP` 카메라의 `sensor_fit`(`AUTO`, `HORIZONTAL`, `VERTICAL`) 매핑과 카메라 축 방향 `dof_focus_offset`을 일치시킨다. `100%` 디스플레이 배율(`devicePixelRatio = 1.0`) 자동 검증에서는 `0.06 Å` 단위셀 와이어프레임에 대한 Cycles의 16샘플 박스 픽셀 필터와 맞추기 위해 `2×` 슈퍼샘플링 프레임버퍼(`FBO`)를 캡처한 뒤 목표 해상도로 박스 필터링한다.

### 엄격한 선언형 스키마 v1.0 및 검증

장면 외형과 카메라 시점은 `style.v1.schema.json`과 `view.v1.schema.json`에서 `"schema_version": "1.0"`과 `"additionalProperties": false`로 고정된 JSON 문서로 저장한다. `atmos_studio/core/schema.py`의 검증기는 두 스키마에 필요한 Draft 2020-12 키워드 부분집합을 파이썬 표준 라이브러리만으로 구현하며, 미등록 키(유사 오타 제안 포함), 잘못된 타입, 비정상 `#RRGGBB` 색상, 음수 반지름, `[0, 1]` 범위 밖의 불투명도, `1.0` 미만 굴절률, 퇴화 표면을 유발하는 0 등치값(isovalue) 입력 시 `SchemaValidationError`를 발생시킨다. 구버전 `v0.1` 프리셋은 `upgrade_legacy_dict()`로 명시적 변환하며, `atmos validate --strict`가 헤드리스 파이프라인의 관문 역할을 한다.

### 원자별 3D 벡터 및 체적 등치면

`atmos_studio/core/vectors.py`는 `forces`, `momenta`, `magmoms`(1차원 스칼라 자기 모멘트는 `+Z` 방향 `[0, 0, m]`으로 승격), `displacement` 및 사용자 배열로부터 원자별 화살표를 생성하며, 초격자 `repeat`와 `crop_z` 슬라이싱 이후에도 벡터 방향과 크기를 유지한다. 원기둥 축과 원뿔 화살촉은 OpenGL과 Cycles에서 동일한 치수를 공유하며, `tail` 및 `center` 앵커, `min_norm`과 `max_len` 제한, 8종 길이 정규화 모드(`none`, `raw`, `unit`, `log`, `sqrt`, `median`, `max`, `percentile`), 5종 컬러맵(`teal_burgundy`, `viridis`, `coolwarm`, `plasma`, `cividis`)을 지원한다.

`atmos_studio/core/isosurface.py`는 표준 256-엔트리 엣지 및 삼각형 룩업 테이블, 선형 엣지 보간, 면적 가중 정점 법선, 삼사정계 분수-데카르트 좌표 및 역전치 법선 변환을 포함한 순수 NumPy 벡터화 Lorensen-Cline Marching Cubes^[20]를 구현한다. 기본 설정(`_default_normalize_volume`)에서 VASP `CHGCAR`와 `AECCAR*` 격자^[21]는 단위셀 부피 `V_cell`로 나누어 `e Å^-3` 단위로 정규화하는 반면, `LOCPOT`(`eV`)과 `ELFCAR`(무차원)은 비정규화 상태를 유지하고 Gaussian `.cube` 파일은 `e bohr^-3` 단위를 유지한다. `1 e bohr^-3 = 6.748 e Å^-3`이므로 `.cube`와 `CHGCAR` 사이에 `.style.json`을 공유할 때는 `isovalue`를 환산해야 한다. `castep2cube` 헤더와 VASP 격자에서는 주기적 래핑이 자동 활성화되며 일반 `.cube` 파일은 비주기 격자 경계를 기본값으로 사용한다. 추출된 삼각형 메시(`vertices`, `normals`, `faces`)는 원시 3차원 배열 대신 프로세스 간 전송되어 IPC 페이로드를 줄이며, OpenGL에서는 양면 반투명 메시로, Cycles에서는 `Transparent Shadow`가 켜진 `Principled BSDF` 표면(기본값 양의 값 `#2B8C9E`, 음의 값 `#A63A50`)으로 렌더링된다. 다만 고전 256-케이스 룩업 테이블은 Lewiner MC33 삼각분할 대비 안장점(saddle) 복셀에서 면 모호성 균열이 생길 수 있다.

### 선언형 에이전트 시각 루프 및 무의존성 MCP 서버

네 가지 모듈이 실행 중인 GUI나 외부 문서 벡터 데이터베이스 없이도 헤드리스 LLM 및 코딩 에이전트 워크플로를 지원한다. 첫째, `atmos_studio/core/diagnostics.py`는 삼사정계 셀(`27`개 주기 이미지)에 대해 결정론적 PBC 최소 이미지 기하 진단을 수행하고 구조 결함 플래그를 반환한다. 지원 항목은 `CLASH`(`d < 0.65 × (r_cov,i + r_cov,j)`), `VACUUM_THIN`(주기적 슬랩 진공층 `10.0 Å` 미만), `WRAP_SPLIT`(주기 경계에 걸쳐 분절된 결합 분자), `FLOATING_ATOM`(최근접 이웃 거리 `3.5 Å` 초과 고립 원자), `ADSORBATE_BURIED`(금속 슬랩 내부에 매몰된 비금속 흡착물), `FORCE_SPIKE`(`||F|| > 5.0 eV/Å`), 셀 및 좌표 무결성 검사(`CELL_DEGENERATE`, `CELL_DISTORTED`, `NON_FINITE_COORD`)와 도메인 자동 분류(`slab_adsorbate`, `slab`, `oxide_crystal`, `bulk_crystal`, `molecule`, `volumetric`)다.

둘째, `atmos_studio/core/look.py`는 `atmos look --auto --check`를 구현하여 CPU PIL 렌더러와 `ViewportScene.project_point_px` 오버레이로 헤드리스 `768 × 768 px` 2×2 컨택트 시트(`Top`, `Side`, `Isometric`, `Auto-Focus` 패널)를 생성한다. 충돌 원자에 버건디 링, `Side` 패널에 슬레이트 블루 수직 진공 브래킷, 활성 흡착물이나 결함 위치에 티얼 포커스 핀을 표시하며 약 120토큰 분량의 JSON 진단 요약을 함께 출력한다. `--sync-gui` 옵션을 지정하거나 `atmos watch <path> --check`를 실행하면 원자적으로 `~/.atmos/live_sync.json` 포인터를 갱신해 열려 있는 데스크톱 스튜디오의 선택형 `750 ms` `QTimer`가 실시간으로 장면을 따라가도록 한다.

셋째, `atmos_studio/core/patch.py`는 파이썬 표준 라이브러리만으로 동작하는 1줄 선언형 패치 엔진(`atmos patch` 및 `atmos_patch`)을 구현하여, 점 표기 스키마 경로(`bonds.radius=0.14`), 카메라 뷰 오버라이드(`view.preset=iso`), 원소 및 선택자 표현(`atom[Pt].color=#475569`, `@sel.style=ball-and-stick`)을 엄격한 v1.0 스키마 검증과 1줄 `difflib` 유사 오타 교정 제안과 함께 적용한다.

넷째, `atmos_studio/mcp_server.py`는 무의존성 JSON-RPC 2.0 `MCP`^[14] stdio 서버(`atmos mcp` / `atmos-mcp`, `atmos install-mcp`로 설정)를 통해 6개 선언형 도구(`atmos_look`, `atmos_inspect`, `atmos_patch`, `atmos_compose`, `atmos_render`, `atmos_validate`)를 제공하며, 전체 도구 JSON 스키마 크기는 `3,626` 바이트(약 `906` 토큰)다. `atmos_inspect`는 선택적으로 불리언 PBC 시맨틱 원자 쿼리(`atmos_studio/core/semantic_query.py`, 배위수 `cn<6`, `defect`, `top_layers`, `adsorbate`, `force>`, `magmom>`, 공간 거리 `within(subquery, r)` 지원)를 실행하고 사전 구조 진단 결과와 사용자 연구 프로필(`atmos_studio/core/profile.py`)을 반환한다. `atmos_compose`(`atmos compose`, `atmos_studio/core/composer.py`)는 폴더나 다중 프레임 궤적을 스캔해 `diagnose_structure`로 충돌이나 파손 프레임을 걸러내고 핵심 프레임을 선별한 뒤, 모든 패널에 동일한 카메라 쿼터니언과 직교 투영 배율을 고정하여 Blender 없이 헤드리스로 `(a)`에서 `(d)`까지의 300 DPI PNG 또는 PDF 논문 그림을 합성한다. `atmos_render`로 전달되는 모든 CLI 인자는 서브프로세스 호출 전에 플래그 인젝션 규칙으로 검증하며, 핵심 `pyproject.toml` 의존성에서 `PySide6`와 `PyOpenGL`을 선택적 `[gui]`/`[qt]` 엑스트라로 분리해 `pip install atmos-studio`가 Linux HPC 노드에서 헤드리스로 동작하도록 했다(`ubuntu-latest` CI `55 s` 통과 검증). 서버와 함께 에이전트 프롬프트 스킬(`skills/atmos/SKILL.md`)도 전체 매뉴얼 `19,669` 바이트(`REFERENCE.md`로 분리 보관)에서 UTF-8 기준 `5,120` 바이트 이하(`5,072` 바이트)로 압축해 코딩 에이전트가 가벼운 컨텍스트 예산 안에서 구조 점검, 시맨틱 선택, 다중 패널 합성 및 렌더링을 수행할 수 있게 했다.

### 데스크톱 워크스페이스, AI 주도 Studio Director 및 연구 프로필 메모리

PySide6 데스크톱 스튜디오는 상단 4개 모드 탭(`View`, `Lighting`, `Selection`, `Agent`), 우측 분할 버튼을 통한 `Render` 패널, 접이식 파라미터 아코디언, 내장 쇼케이스 시편 6종, 드래그 및 우클릭 편집이 가능한 `Favorites` 툴바, 원자별 스타일과 점광원을 지정하는 `AtomContextPopover`, `Ctrl+K` 커맨드 팔레트, 그리고 `Auto`/`Dynamic`/`Fixed` 궤적 재결합 모드를 제공한다. 3D 캔버스를 가리는 플로팅 오버레이 대신, 모든 AI 주도 상호작용은 우측 `Agent` 탭과 구조화된 `Research Profile & AI Memory` 대화상자, CLI, MCP 안에 깔끔하게 통합했다(`atmos_studio/core/semantic_query.py`, `atmos_studio/core/profile.py`, `atmos_studio/core/director.py`, `atmos_studio/core/spatial.py`). 구조를 불러오면 `50 ms` 이내(LLM 토큰 0)에 로컬 PBC 배위수, 표면층, 흡착물, 힘 스파이크 분석이 실행되어 `Agent` 탭 상단에 원클릭 `Structure Findings` 강조 칩을 표시한다. `Guide Me` 버튼을 누르면 현재 구조와 사용자 선호도에 맞춘 대화형 `Grill-Me` 제안 카드(`★ Recommended` 표시, 원클릭 `Accept Recommended` 및 동적 AI `propose_choices` 카드 지원)가 열린다. 사용자가 목표 참조 그림을 첨부하거나 붙여넣으면(`Ctrl+V`) ATMOS가 `[TARGET REFERENCE FIGURE | CURRENT ATMOS RENDER]` 좌우 비교 이미지를 합성해 비전 지원 백엔드가 스타일을 역설계하도록 돕고, 선택형 `Auto-Director` 루프는 갱신된 뷰포트와 PBC 진단을 최대 3라운드까지 자동 점검 및 보정한 뒤 단일 `Ctrl+Z` 실행 취소 단계로 기록한다. 별도 JSON 파일을 열지 않고도 GUI 양식(`Profile` 또는 `atmos profile`)에서 연구 주제, 목표 저널, 기본 배경/팔레트/언어, 시각화 노트, 상시 지침을 입력할 수 있으며, 프롬프트 주입 길이는 `<= 650`자로 엄격히 제한하고 `Guide Me`, `Keep`, `Undo Turn`, 렌더 내보내기 이력으로부터 로컬 선호도를 자동 학습한다(`Reset Learned` 초기화 지원). 또한 무소음 `atmos watch` 폴링(`750 ms` `QTimer`, `...` 메뉴에서 전환)과 역방향 공간 피드백(`~/.atmos/spatial_selection.json`, `Agent` 탭 `@sel` 칩, `AtomContextPopover`의 `Copy @sel` / `Ask AI`)으로 직접 3D 선택과 내장 및 외부 MCP 에이전트를 연결한다. 핵심 시각화, 시맨틱 쿼리, 다중 패널 합성, CLI, 스키마 검증, Cycles 렌더링은 클라우드 LLM API 없이 완전히 오프라인으로 동작하며, 선택형 Studio Agent 호출 시에만 프롬프트와 장면 요약이 선택한 외부 제공자로 전송된다.

## 결과 및 고찰

### OpenGL 3.3과 Cycles 간의 기하학적 정합성

자동화 테스트(`tests/test_viewport_cycles_parity.py`)는 17개 형상 및 카메라 시나리오에서 실루엣 중첩률(`IoU`)과 무게중심 오차를 검증한다. 전경 실루엣은 OpenGL에서 `max_rgb(|RGB_GL - RGB_bg|) > 8`(`RGB_bg = (14, 18, 22)` 또는 `(255, 255, 255)`), Cycles에서 `alpha > 12` 기준으로 이진화했다. 그림 2는 OpenGL 3.3과 Blender 5.2.3 Cycles 렌더 비교 및 전체 17개 케이스 분포를 제시하며, 표 2는 실제 검증 실행(`paper/figures/parity_metrics.json`)의 모든 수치를 수록한다. `IoU`와 무게중심 오차는 기하학적 프레이밍과 투영 정합성만을 정량화하므로, 그림 2a,b에서 확인되듯 OpenGL Blinn-Phong과 Cycles 경로 추적 재질 간의 광도 차이는 별개다.

**그림 2.** OpenGL 3.3과 Blender 5.2.3 Cycles의 기하학적 정합성. (a) OpenGL 3.3 및 (b) Cycles로 렌더링한 베벨 모서리와 내부 중심 결합 포함 `MnO6` 배위 다면체(`IoU = 0.9904`, `err = 0.17 px`). (c) OpenGL 3.3 및 (d) Cycles로 렌더링한 원자, 표면 분할 이색 결합, 주기 단위셀, 3D 힘 벡터, 이중 체적 등치면의 복합 `CO/Pt(111)` 장면(`IoU = 0.9897`, `err = 0.20 px`). (e) 비공백 시나리오 16종의 실루엣 `IoU`(`0.9732`에서 `0.9981`)와 무게중심 오차(`0.01`에서 `0.40 px`), 그리고 `near_clip_03`의 0픽셀 근평면 클리핑 일치(빈 다이아몬드).

**표 2. 전체 17개 테스트 시나리오에 대한 OpenGL 3.3 및 Blender 5.2.3 Cycles 기하학적 정합성 결과**

| 테스트 시나리오 | 해상도 (px) | 실루엣 `IoU` (기준 >= 0.97) | 무게중심 오차 (px, 기준 <= 1.5) | GL / Cycles 전경 픽셀 |
|---|---|---|---|---|
| `atoms_ortho_cell` | 320 × 320 | 0.9732 | 0.18 | 7,821 / 7,965 |
| `atoms_bonds_nocell` | 320 × 320 | 0.9908 | 0.09 | 15,771 / 15,644 |
| `atoms_persp_fit` | 320 × 320 | 0.9910 | 0.12 | 4,758 / 4,739 |
| `persp_portrait_auto` | 240 × 400 | 0.9899 | 0.19 | 5,715 / 5,669 |
| `ortho_vertical_landscape` | 400 × 240 | 0.9906 | 0.23 | 5,846 / 5,807 |
| `portrait_tall_ortho` | 200 × 400 | 0.9862 | 0.06 | 3,731 / 3,741 |
| `polyhedra_atoms_on` | 320 × 320 | 0.9904 | 0.17 | 17,644 / 17,733 |
| `polyhedra_noatoms` | 320 × 320 | 0.9818 | 0.40 | 19,644 / 20,009 |
| `vectors_forces` | 320 × 320 | 0.9913 | 0.14 | 24,130 / 23,979 |
| `isosurfaces_noatoms` | 320 × 320 | 0.9979 | 0.01 | 29,106 / 29,098 |
| `co_pt111_composite` | 320 × 320 | 0.9897 | 0.20 | 15,781 / 15,819 |
| `persp_horizontal_portrait` | 240 × 400 | 0.9884 | 0.28 | 4,928 / 4,885 |
| `persp_24mm_square_offaxis` | 320 × 320 | 0.9853 | 0.05 | 24,562 / 24,208 |
| `bicolor_foreshortened_only` | 320 × 320 | 0.9922 | 0.25 | 46,390 / 46,027 |
| `near_clip_03` (0-px 제거) | 200 × 200 | 1.0000 (공백) | 0.00 | 0 / 0 |
| `specimen_04_chgdiff_shipped_dof_720` | 720 × 720 | 0.9975 | 0.15 | 131,621 / 131,590 |
| `specimen_05_mlip_forces_720` | 720 × 720 | 0.9981 | 0.05 | 164,113 / 164,026 |

비공백 시나리오 16종 전반에서 실루엣 `IoU`는 `0.97325`(반올림 `0.9732`, `0.06 Å` 와이어프레임 서브픽셀 래스터화 차이로 드라이버 실행에 따라 `0.9735`까지 변동)에서 `0.99814` 범위를 보였고, 무게중심 오차는 `0.01`에서 `0.4001 px` 이내였다. `near_clip_03`에서는 `clip_start = 0.50` 앞쪽 `z = 0.30`에 놓인 원자가 양 엔진 모두에서 전경 `0`픽셀로 제거되었다. `atoms_ortho_cell`이 `devicePixelRatio = 1.0` 환경에서 `2×` 슈퍼샘플링 캡처에 의존하기 때문에(`100%` Windows 배율에서 `2×` 슈퍼샘플링 없이 측정하면 `IoU`는 `0.9562`로 하락), 16종 비공백 정합성 결과는 최대 `720 px` 해상도까지 프레이밍, 원근 왜곡, 투영 경계의 기하학적 일치를 입증한다.

### 과학적 사례 연구

그림 3은 `examples/dilab_specimens/`의 스키마 검증 `.style.json`과 `.view.json` 쌍으로부터 직접 생성한 Cycles 렌더 4종이다. 패널 (a)는 단사정계 `Li2MnO3`(`C2/m`)^[22] 구조에 Cordero 공유 반지름^[23]으로 금속 모서리 베벨 `MnO6` 배위 팔면체를 정의하고 Wyckoff 사이트별 `Li` 색상(`Li_4h`, `Li_2c`, `Li_2b`)과 `PERSP` DoF를 적용했다. 패널 (b)는 평탄한 `(4×4)` 4층 `Pt(111)` 슬랩에 흡착된 `CO`를 공간충전형 Pt 반지름(`1.38 Å`, Bondi 주족/전이금속 vdW 표^[24–26] 대신 Pt 공유/금속 스케일과 공-막대 `C = 0.40 Å`, `O = 0.38 Å` 조합), 이중 `±0.015 e bohr^-3` Marching Cubes 전하밀도차 로브(`#2B8C9E` 축적, `#A63A50` 결핍), `Transparent Shadow`, 흡착물 초점 `f/4.0` 조리개로 렌더링했다. 패널 (c)는 `CO/Pt(111)`의 MLIP 원자별 완화 힘을 `tail` 앵커와 `teal_burgundy` 크기 매핑 화살표로 중첩 표시하며, 고정된 하부 슬랩 층은 힘이 0이므로 화살표가 표시되지 않는다. 패널 (d)는 Co 점광원, 방사형 광학 헤일로, 표면 분할 이색 결합을 적용한 평면 `Co-N4` 그래핀 단원자 촉매^[27]다. 추가로 무질서 `Li2S + PxSy` MLIP 합성 스냅샷^[28]과 5프레임 `O/Ag(111)` NEB 궤적이 `Built-in Examples`에 기본 탑재되어 있다.

**그림 3.** 스키마 검증 ATMOS v1.0.0 시편에서 직접 생성한 Cycles 렌더(`atmos render`, 1200 × 1200 px). (a) Wyckoff 사이트 색상과 베벨 `MnO6` 다면체가 적용된 단사정계 `Li2MnO3`(`C2/m`). (b) 이중 반투명 Marching Cubes 로브, `Transparent Shadow`, `f/4.0` DoF가 적용된 `CO/Pt(111)` 차분 전하밀도(`±0.015 e bohr^-3`). (c) `teal_burgundy` 컬러맵(`tail` 앵커)으로 매핑된 `CO/Pt(111)` MLIP 원자별 힘 화살표. (d) Co 점광원, 방사형 헤일로, 표면 분할 이색 결합이 적용된 평면 `Co-N4` 그래핀 단원자 촉매.

### 해시 고정 스케일링, OpenGL 궤도 프레임률 및 Marching Cubes 성능

벤치마크 스위트 A, B, C는 Windows 11 빌드 26300(`Windows-10-10.0.26300-SP0`), AMD Ryzen 7 7800X3D CPU, 가용 RAM `31.06 GiB`(물리 `32 GB`), NVIDIA GeForce RTX 5070 Ti GPU(`OpenGL 3.3.0`, Cycles `OPTIX`), Python 3.10.0, NumPy 2.2.6, SciPy 1.15.3, PySide6 6.12.0, ASE 3.29.0, Blender 5.2.3 LTS, OVITO 3.16.0(`uv` 격리 환경)에서 실행했다. `14:50Z` 탐색 초안 실행 후 `15:02Z`에 `benchmarks/protocol.json`을 해시 고정(`protocol_sha256: 9432b8a1`)하고 커밋 `6284a49`(`git_dirty = false`)에서 최종 실행했다. CPU 및 콜드 렌더는 워밍업 `1`회 후 본 측정 `5`회, 상주 데몬은 `3`개 세션(`27`회 궤도 시점)을 측정했으며, 산포는 선형 보간 사분위범위(`IQR = q75 - q25`)로 보고한다. 6개 공학적 합격 기준을 모두 통과했다.

그림 4a,b와 표 3은 스위트 A 내부 스케일링을 요약한다. 주기적 FCC Cu에서 결합 탐색은 `400`원자 미만에서는 전체 쌍 NumPy 행렬을 사용하고(`108`원자에서 `4.58 ms`) 그 이상에서는 `cKDTree`로 전환되어(`864`원자에서 `0.81 ms`) 그림 4a의 변곡점이 나타난다. `cKDTree` 구간 5개 Cu 크기(`864`에서 `108,000`원자)에서 `ViewportScene.from_neutral_dict`는 `N^1.05`로 스케일링하며, `23,328`원자(`132,300`결합)를 `45.90 ms`(`IQR 1.31 ms`, `bond_pack = 13.79 ms`), `108,000`원자(`626,580`결합)를 `213.73 ms`(`bond_pack = 57.53 ms`)에 구축한다. `1280 × 800` OpenGL 3.3 궤도 드래그(`swapInterval = 0`, `glFinish()`)에서는 적응형 드래그 LOD가 `20,000`원자 및 `50,000`결합 초과 시에만 작동하므로 프레임률이 비단조적으로 변한다. `23,328`원자 Cu는 드래그 중 결합 원기둥을 생략해 `1,440.92 FPS`(`0.69 ms/frame`, LOD 해제 시 `997.01 FPS`)에 도달하는 반면, `864`원자 Cu는 전체 결합을 그려 `499.50 FPS`를 기록한다. `108,000`원자 Cu에서는 `415.11 FPS`(`2.41 ms/frame` LOD 활성, LOD 해제 시 `412.54 FPS`, 단독 `GL_TIME_ELAPSED` GPU 중앙값 `0.14`에서 `1.53 ms`로 프레임 페이싱은 주로 Qt/드라이버 제출 오버헤드가 지배)를 유지한다. `Li2S + PxSy` MD 스냅샷의 합성 `4×5×2` 주기 타일링(`107,160`원자, 선택적 P-S 결합 `82,160`개)은 `856.90 FPS`를 달성했다. 반면 `BaTiO3` 배위 다면체 추출은 초선형적으로 증가하며(`8,640`원자, 다면체 `1,728`개에서 `708.00 ms`), 동적 프레임별 궤적 재결합은 `cKDTree` + VBO 업로드 비용 전체(`108k`원자 기준 합산 약 `386 ms`)가 발생하므로 `10^5`원자 이상 대화형 성능은 정적 위상 원자 및 결합 장면에 한정된다.

**그림 4.** 성능 벤치마크(`benchmarks/results.json`). (a) CPU 장면 변환, 결합 탐색, `ViewportScene` 구축, `BaTiO3` 다면체 추출 시간(IQR 오차막대 및 `N >= 864` 5점 `N^1.05` 피팅). (b) 희소 다중 로브 및 조밀 Schwarz-P 해석 격자에 대한 순수 NumPy Marching Cubes 실행 시간과 `150^3` `500 ms` 기준선 비교. (c) 콜드 CLI(`n = 5`), 상주 데몬 초기 기동(`n = 3`), 캐시된 카메라 회전(`n = 27`, `15.52×` 가속)의 Cycles `OPTIX` 지연 시간 비교. (d) ATMOS OpenGL/Cycles, OVITO OpenGL/Tachyon, ASE 2D `plot_atoms`의 외부 서브프로세스 10-회전 비교(빈 마커는 2D 원자 전용 출력, `TO`는 시간 초과).

**표 3. 원자 장면 구축, OpenGL 궤도 드래그, 다면체 및 Marching Cubes의 스위트 A 내부 스케일링 중앙값(n = 5 반복)**

| 시스템 / 격자 | 규모 (`원자 / 결합` 또는 `삼각형`) | 장면 구축 (`ms`, IQR) | 패킹 / 추출 (`ms`, IQR) | 최대 Py (`MB`) | 네이티브 GL 드래그 (`FPS`, LOD) |
|---|---|---|---|---|---|
| FCC Cu (`1×1×1`) | 108 / 450 | 5.14 (0.64) | 0.08 (0.01) | 0.12 | 1,165.50 (off) |
| FCC Cu (`2×2×2`) | 864 / 4,356 | 1.43 (0.04) | 0.26 (0.00) | 0.98 | 499.50 (off) |
| FCC Cu (`3×3×3`) | 2,916 / 15,606 | 4.68 (0.76) | 1.74 (0.03) | 3.49 | 875.66 (off) |
| FCC Cu (`6×6×6`) | 23,328 / 132,300 | 45.90 (1.31) | 13.79 (1.60) | 29.41 | 1,440.92 (on) |
| FCC Cu (`10×10×10`) | 108,000 / 626,580 | 213.73 (24.39) | 57.53 (2.86) | 139.25 | 415.11 (on) |
| Li-P-S 합성 (`4×5×2`) | 107,160 / 82,160 | 194.16 (33.11) | 11.01 (0.44) | 27.67 | 856.90 (on) |
| `BaTiO3` 다면체 (`4×4×4`) | 2,560 / 512 poly | 249.31 (97.41) | -- | 2.88 | -- |
| `BaTiO3` 다면체 (`6×6×6`) | 8,640 / 1,728 poly | 708.00 (21.03) | -- | 9.60 | -- |
| Marching Cubes (`150^3` 다중 로브) | 3.375M vox / 43,216 tris | -- | 54.22 (3.43) | 105.28 | -- |
| Marching Cubes (`150^3` Schwarz-P) | 3.375M vox / 334,288 tris | -- | 186.35 (4.61) | 251.74 | -- |
| Marching Cubes (`240^3` Schwarz-P) | 13.824M vox / 859,264 tris | -- | 665.97 (17.46) | 586.50 | -- |
| `04_co_pt111_chgdiff.cube` (이중) | 40×36×56 / 3,552 tris | 23.06 (1.33, 전체) | 3.93 (0.27) | 4.73 | -- |

순수 NumPy Marching Cubes는 컴파일 C 확장 없이도 `150^3`(`3.375M` 복셀) 격자를 `54.22 ms`(`multi_lobe`)와 `186.35 ms`(`schwarz_p`)에 추출해 `500 ms` 기준을 충족했으며, `40 × 36 × 56` `CO/Pt(111)` `.cube` 파일은 이중 로브를 `3.93 ms`(ASCII 파싱 포함 총 `23.06 ms`)에 추출했다. `240^3` `schwarz_p`에서는 `665.97 ms`와 최대 파이썬 메모리 `586.50 MB`가 소요되었다.

### 상주형 Cycles 데몬 및 타 패키지 비교 벤치마크

그림 4c는 복합 `CO/Pt(111)` 장면(`66`원자, `64`다면체, `66`벡터, `2`등치면, `960 × 720`, `16` `OPTIX` 샘플)에서 스위트 B의 상주형 `--preview-server` 데몬을 측정한 결과다. 콜드 CLI 렌더링은 시점당 `3,973.64 ms`(`n = 5`, `IQR 179.58 ms`, 가상 커밋 `3.47 GB`)가 걸린다. 상주 데몬은 초기 기동 `2,084.90 ms`(`n = 3`)와 최초 BVH 구축 `1,235.35 ms`(가상 커밋 `3.75–4.19 GB`, GPU VRAM은 미계측) 이후 궤도 1에서 9번 시점이 `256.01 ms`(`IQR 67.36 ms`, `n = 3` 세션 통합 `n = 27`, 세션별 중앙값 `263.84`, `260.66`, `250.73 ms`로 세션 단위 `15.06×`에서 `15.85×` 가속, `2,000`회 부트스트랩 95% 신뢰구간 `[13.82, 16.78]`)로 감소한다. 10개 시점 전체 시간은 데몬 내부 기준 `6.66×`(프로세스 기동 포함 외부 서브프로세스 기준 `5.49×`) 단축되었다.

**표 4. 스위트 C 외부 서브프로세스 타 패키지 비교 (`960 × 720`, 중앙값 및 괄호 안 IQR)**

| 장면 (`원자 수`) | 지표 (`n`) | ATMOS GL (GPU) | OVITO GL (GPU) | ATMOS Cycles (`OPTIX` GPU) | OVITO Tachyon (CPU) | ASE 2D (`plot_atoms`) |
|---|---|---|---|---|---|---|
| `Cu` (`108`) | 콜드 (`n = 5`, s) | 2.69 (0.09) | **1.20** (0.07) | 3.88 (0.02) | **1.85** (0.21) | 1.48 (0.05) |
| | 10-회전 (`n = 3`, s) | 4.00 (0.04) | **3.10** (0.14) | **6.15** (0.21) | 6.25 (0.15) | 4.38 (0.16) |
| | 회전 1~9 (`n = 27`, ms) | **92.07** (8.64) | 115.47 (64.00) | **167.26** (39.47) | 452.82 (41.34) | 268.88 (61.18) |
| `Cu` (`13,500`) | 콜드 (`n = 5`, s) | 2.90 (0.11) | **1.19** (0.15) | 4.47 (0.23) | **1.91** (0.01) | 21.80 (0.39) |
| | 10-회전 (`n = 3`, s) | 4.00 (0.03) | **2.60** (0.11) | **7.06** (0.12) | 10.09 (1.02) | TO (>180 s) |
| | 회전 1~9 (`n = 27`, ms) | **82.79** (75.99) | 95.32 (10.72) | **232.19** (121.50) | 802.75 (140.23) | -- |
| `Cu` (`108,000`) | 콜드 (`n = 5`, s) | 3.08 (0.10) | **1.43** (0.03) | 6.29 (0.10) | **2.35** (0.03) | TO (>45 s, `n = 1`) |
| | 10-회전 (`n = 3`, s) | 4.55 (0.31) | **2.57** (0.08) | **11.11** (0.33) | 13.46 (1.06) | -- |
| | 회전 1~9 (`n = 27`, ms) | **70.30** (79.30) | 93.67 (6.85) | **448.36** (111.62) | 1,184.78 (197.68) | -- |
| `BaTiO3` (`2,560`) | 콜드 (`n = 5`, s) | 2.55 (0.02) | **1.06** (0.01) | 5.54 (0.03) | **1.86** (0.01) | 4.35 (0.02, 2D) |
| | 10-회전 (`n = 3`, s) | 3.69 (0.01) | **2.05** (0.06) | **9.37** (0.09) | 9.62 (0.17) | 33.52 (0.40, 2D) |
| | 회전 1~9 (`n = 27`, ms) | 75.83 (38.45) | **68.33** (9.64) | **364.08** (35.57) | 822.01 (75.51) | 3,195.06 (49.94, 2D) |
| `CO/Pt(111)` (`66`) | 콜드 (`n = 5`, s) | 2.32 (0.01) | **1.07** (0.01) | 2.94 (0.06) | **1.46** (0.08) | 1.31 (0.01, 2D) |
| | 10-회전 (`n = 3`, s) | 3.16 (0.02) | **1.92** (0.02) | **5.20** (0.12) | 5.90 (0.11) | 3.36 (0.06, 2D) |
| | 회전 1~9 (`n = 27`, ms) | **49.23** (7.15) | 53.97 (2.59) | **132.59** (9.66) | 444.39 (73.50) | 179.53 (26.79, 2D) |

스위트 C 비교(그림 4d, 표 4) 해석에는 네 가지 실험 조건을 함께 고려해야 한다. 첫째, ATMOS Cycles는 RTX 5070 Ti `OPTIX` GPU 경로 추적(`16`샘플, OIDN GPU 디노이징)을 사용하는 반면 OVITO 내장 Tachyon 엔진은 CPU 스레드에서 실행된다. 둘째, ATMOS Cu 실행은 최대 `626,580`개 결합 원기둥을 함께 렌더링하는 반면 OVITO와 ASE Cu 러너는 원자만 그리며, ASE `plot_atoms`는 3D 다면체나 등치면 없이 2D 투영만 출력한다(`Cu 108k`에서는 `45 s` 콜드 시간 초과). 셋째, `batoms`(2.4.0.1)는 Blender 5.2.3 LTS에서 임포트 오류(`ModuleNotFoundError: No module named 'batoms.base'`)로 실행되지 않았고 `povray`/`pvengine`은 `PATH`에 없어 측정에서 제외했다. 넷째, `CO/Pt(111)` 선언형 JSON(`style.v1.json` `169`줄 + `view.v1.json` `18`줄)은 PBR 재질, 3점 조명, DoF, 이중 등치면을 모두 명세하는 반면 최소 OVITO(`11`줄) 및 ASE(`8`줄) 스크립트는 기본 조명과 평면 투영을 사용한다.

이 조건에서 OVITO OpenGL은 C++ 초기화 시간(`11.36`에서 `48.29 ms`)이 PySide6/Qt(`1.39`에서 `2.04 s`)보다 훨씬 짧기 때문에 모든 단일 콜드 프레임(`1.06–1.43 s` 대 `2.32–3.08 s`)과 모든 10-회전 합계(`1.92–3.10 s` 대 `3.16–4.55 s`)에서 ATMOS OpenGL보다 빠르다. 마찬가지로 OVITO CPU Tachyon도 모든 단일 콜드 프레임(`1.46–2.35 s` 대 `2.94–6.29 s`)에서 ATMOS Cycles보다 빠르다. 시점별 GPU 래스터화(`n = 3` 세션)에서는 ATMOS OpenGL(`49.23–92.07 ms`)이 `BaTiO3`를 제외한 5개 중 4개 장면에서 OVITO OpenGL(`53.97–115.47 ms`)보다 소폭 빠르지만 IQR 변동(`최대 79.30 ms`) 대비 차이는 작다. 10-회전 레이트레이싱에서는 ATMOS Cycles(`OPTIX`)가 5개 장면 모두에서 CPU Tachyon보다 짧은 총 시간을 기록했다(`Cu 13.5k` `7.06` 대 `10.09 s`, `Cu 108k` `11.11` 대 `13.46 s`, `CO/Pt(111)` `5.20` 대 `5.90 s`, `Cu 108` `6.15` 대 `6.25 s`, `BaTiO3` `9.37` 대 `9.62 s`). 자동화 렌더 검사는 PNG 판독 가능성과 비영(non-zero) 픽셀 분산만을 확인하며, 렌더러 간 지각적 화질 동등성은 주장하지 않는다.

### 에이전트 시각 루프 정확도 및 토큰 효율

결정론적 물리 오버레이와 압축 선언형 스키마가 명령형 문서 + 원본 뷰포트 이미지 방식 대비 LLM 정확도와 컨텍스트 효율을 실제로 개선하는지 검증하기 위해, 3개 모델(`gemini-3.1-flash-lite` 경량 API, `claude-haiku` 경량 CLI, `claude-sonnet` 프론티어 CLI)과 3개 조건에 걸쳐 사전 등록된 144회 벤치마크(`benchmarks/agent_eval/protocol.json`, `protocol_sha256: 60558fd2`)를 수행했다. 세 조건은 `Blind`(좌표와 프롬프트만 제공), `Imperative + Raw`(전체 `19,669`바이트 `REFERENCE.md` + 무주석 단일 시점 `1024 × 1024` PNG, 명령형 MCP 도구^[15]의 대용량 문서 + 원본 스크린샷 패턴 모사), `ATMOS Visual-Loop`(`4,956`바이트 `SKILL.md` + `atmos look --auto --check` 2×2 컨택트 시트 + 압축 진단 JSON)이다. 트랙 A는 익명화된 파일명 12종(`case_01`에서 `case_12`: 정상 대조군 `4`종과 결함 주입 구조 `8`종, 총 `9`개 정답 결함 코드: `case_01` 주기 경계 `CLASH`, 셀 내부 `CLASH`, `VACUUM_THIN`, `ADSORBATE_BURIED`, `FLOATING_ATOM`, `WRAP_SPLIT`, `FORCE_SPIKE`, 복합 `CLASH` + `VACUUM_THIN` 슬랩)으로 구성된다. 트랙 B는 플래그 힌트가 전혀 없는 논문 그림 합성 과제 `4`종을 스키마 검증과 파싱된 `atmos render` 액션 동등성으로 엄격 채점했다. 전체 12개 시편에서 헤드리스 `atmos look --auto --check` 실행 시간 중앙값은 `104.42 ms`(`50.31`에서 `165.24 ms`)로 `300 ms` 지연 기준(`KC-4`)을 여유 있게 통과했다.

**그림 5.** 실측 에이전트 시각 루프 벤치마크(`benchmarks/agent_eval/results.json`, `protocol_sha256: 60558fd2`). (a) 익명 구조 `12`종에 대한 `Blind`, `Imperative + Raw`, `ATMOS Visual-Loop` 조건별 트랙 A 구조 결함 검출 F1(빗금 `0.80*` 막대와 `cap` 표시는 `Imperative + Raw` `5/12`회 이후 Claude Pro 5시간 사용량 한도로 중단된 `claude-sonnet` 결과를 나타냄). (b) `gemini-3.1-flash-lite`의 과제당 무오버헤드 Gemini API 실측 토큰 수로, 트랙 A에서 `3.06×`(`3,131` 대 `9,591`), 트랙 B에서 `2.47×`(`3,242` 대 `7,997`) 절감을 보여준다. (c) 무힌트 과제 `4`종에 대한 트랙 B 논문 그림 합성 평균 점수.

**표 5. 트랙 A(`n = 12` 결함 진단) 및 트랙 B(`n = 4` 그림 합성) 다중 모델 에이전트 벤치마크 결과(별표는 Claude Pro 5시간 사용량 한도 중단 표시)**

| 모델 (등급) | 조건 | 트랙 A 유효 | 트랙 A F1 (완전일치 %) | 정상 오탐률 | 트랙 A 중앙값 토큰 | 트랙 B 통과 (점수 / 토큰) |
|---|---|---|---|---|---|---|
| `gemini-3.1-flash-lite` (경량) | `Blind` | 12/12 | 0.364 (50.0%) | 0.0% | 2,044 (API) | 0/4 (0.083 / 463) |
| `gemini-3.1-flash-lite` (경량) | `Imperative + Raw` | 12/12 | 0.500 (58.3%) | 0.0% | 9,591 (API) | 4/4 (1.000 / 7,997) |
| `gemini-3.1-flash-lite` (경량) | **`ATMOS Visual-Loop`** | 12/12 | **1.000 (100.0%)** | **0.0%** | **3,131** (API, `3.06×`) | **4/4 (1.000 / 3,242)** |
| `claude-haiku` (경량) | `Blind` | 12/12 | 0.889 (83.3%) | 0.0% | 10,606 (CLI) | 0/4 (0.208 / 7,340) |
| `claude-haiku` (경량) | `Imperative + Raw` | 12/12 | 0.889 (83.3%) | 0.0% | 157,747 (CLI) | 4/4 (1.000 / 154,478) |
| `claude-haiku` (경량) | **`ATMOS Visual-Loop`** | 12/12 | **0.947 (91.7%)** | **0.0%** | **109,986** (CLI, `1.43×`) | **4/4 (1.000 / 138,719)** |
| `claude-sonnet` (프론티어) | `Blind` | 12/12 | 1.000 (100.0%) | 0.0% | 8,489 (CLI) | 0/4 (0.392 / 6,369) |
| `claude-sonnet` (프론티어) | `Imperative + Raw` | 5/12* | 0.800 (80.0%)* | 0.0%* | 169,107* (CLI) | 0/4* (한도 중단) |
| `claude-sonnet` (프론티어) | `ATMOS Visual-Loop` | 0/12* | -- (한도 중단) | -- | -- | 0/4* (한도 중단) |

그림 5와 표 5는 실측 결과를 정리한다. 트랙 A에서 장문의 문서와 무주석 원본 스크린샷은 경량 모델 성능 향상에 거의 기여하지 못했다. `gemini-3.1-flash-lite`는 `F1 = 0.500`(완전일치 `58.3%`)에 머물렀고 `claude-haiku`는 `0.889`(완전일치 `83.3%`)로 제자리걸음이었다. 반면 `ATMOS Visual-Loop`로 전환하자 `gemini-3.1-flash-lite`는 `F1 = 1.000`(완전일치 `100.0%`, 정상 오탐률 `0.0%`), `claude-haiku`는 `F1 = 0.947`(완전일치 `91.7%`, 정상 오탐률 `0.0%`)로 크게 개선되었다. 고정 Claude Code CLI 하니스 캐시를 배제한 순수 Gemini API `usageMetadata` 기준에서 `ATMOS Visual-Loop`는 트랙 A 과제당 중앙값 토큰을 `3.06×` 줄여(총 중앙값 `3,131`, 항목별 중앙값 텍스트 `2,025`, 이미지 `1,089`, 출력 `15` 대 `Imperative + Raw` `9,591`), `>= 3.0×` 토큰 절감 기준(`KC-2`)과 `<= 10%` 오탐률 기준(`KC-3`)을 모두 통과했다. 고정 CLI 하니스 캐시가 포함된 `claude-haiku`에서도 트랙 A 토큰이 `1.43×` 감소했다(`109,986` 대 `157,747`). 트랙 B에서는 모든 `Blind` 모델이 실패했으나(`0/4` 통과, `claude-sonnet` 평균 점수 `0.392`), `ATMOS Visual-Loop`를 사용한 두 경량 모델 모두 `4/4`(`1.000`)를 달성했고 `gemini-3.1-flash-lite`는 실측 토큰을 `2.47×` 절감했다(`3,242` 대 `7,997`).

두 가지 부정적 또는 부분적 결과도 재실행이나 필터링 없이 그대로 보고한다. 첫째, `claude-sonnet`은 트랙 A `Blind` `12/12`, 트랙 B `Blind` `4/4`, 트랙 A `Imperative + Raw` `5/12`(이 중 `case_01`의 주기 경계 `CLASH`를 놓쳐 `F1 = 0.800`)를 마친 시점에 Claude Pro 5시간 롤링 사용량 한도에 도달해 트랙 A `0/12` 및 트랙 B `0/4`의 프론티어 `ATMOS Visual-Loop` 셀이 미완료로 남았다. 둘째, 사전 등록 기준 `KC-1`은 모든 경량 `ATMOS` 모델이 트랙 A에서 `0.90` F1과 최고 `Frontier Blind` F1을 동시에 초과할 것을 요구했다. 두 경량 모델 모두 `0.90`을 넘었고(`1.000`, `0.947`) 트랙 B에서는 `Frontier Blind`를 압도했으나(`1.000` 대 `0.392`), `3`에서 `102`개 원자 좌표 전체가 텍스트로 주어진 트랙 A에서 `claude-sonnet Blind`가 `1.000`으로 동률을 기록해 `KC-1`은 부분 충족으로 판정되었다.

## 한계 및 결론

ATMOS Studio v1.0.0에는 실무적 제약 사항이 남아 있다. 데스크톱 OpenGL GUI CI 검증은 Windows 10/11과 macOS(`windows-latest`, `macos-latest`)를 대상으로 하며, Linux CI(`ubuntu-latest`)는 Qt와 OpenGL 없는 헤드리스 CLI, 물리 진단, `atmos look`, `atmos patch`, `atmos mcp` 및 휠 패키징을 검증한다. macOS에서는 Apple이 OpenGL(4.1 상한)을 지원 중단 예정으로 분류했고 본 논문의 모든 성능 벤치마크는 단일 고사양 Windows 워크스테이션에서 측정되었다. 정합성 테스트는 `devicePixelRatio = 1.0` 환경의 `2×` 슈퍼샘플링과 `720 px` 해상도까지 기하학적 정렬을 검증하므로 광도 색상 보정과 네이티브 HiDPI 배율은 미검증 상태다. 배위 다면체 추출(`8,640`원자 `708 ms`), 동적 프레임별 궤적 재결합, 고전 256-케이스 Marching Cubes 안장점 모호성, 비정규화 `.cube` 대 부피 정규화 `CHGCAR` 등치값 단위(`6.748×` 계수) 역시 사용자가 유의해야 한다. 에이전트 벤치마크에서 트랙 A(`n = 12`)와 트랙 B(`n = 4`)는 다중 턴 실시간 궤적 편집이 아닌 합성 DFT/MLIP 진단 시나리오이며, Claude CLI 토큰 합계에는 고정 하니스 프롬프트 캐시가 포함되었고 `claude-sonnet` 도구 조건은 5시간 사용량 한도로 중단되었다. 마지막으로 핵심 시각화, `atmos look`, `atmos patch`, `atmos watch`, `atmos mcp`, Blender Cycles 렌더링은 오프라인으로 동작하지만(Blender 4.x/5.x는 사용자가 별도 설치, `OPTIX`는 NVIDIA 전용), 선택형 LLM 기능은 외부 모델 API에 의존한다.

ATMOS Studio v1.0.0은 OpenGL 3.3 탐색, Blender Cycles 경로 추적, 스키마 검증 JSON 프리셋, 헤드리스 에이전트 시각 진단(`atmos look` 및 `atmos mcp`)을 단일 의존성 격리 파이프라인으로 통합했다. 뷰포트에서 대화형으로 구도와 스타일을 잡거나 자율 에이전트가 결정론적으로 점검한 구조는 수동 카메라 재현 없이 검증된 JSON 파일만으로 Cycles에서 동일하게 렌더링하고 재현할 수 있다.

## 데이터 및 소프트웨어 가용성

ATMOS Studio v1.0.0 소스 코드, JSON 스키마(`atmos_studio/schemas/`), 큐레이션 쇼케이스 시편(`examples/dilab_specimens/`), OpenGL-Cycles 정합성 테스트(`tests/test_viewport_cycles_parity.py`), 성능 벤치마크(`benchmarks/results/`, `benchmark_summary.json`), 사전 등록 에이전트 시각 루프 벤치마크(`benchmarks/agent_eval/`)는 https://github.com/polar2251/atmos-studio (미러: https://github.com/dilab-pnu/atmos)에서 MIT 라이선스로 공개되어 있으며, Blender 런타임 모듈(`scene_builder.py`, `addon/atmos_studio/`)은 `MIT OR GPL-3.0-or-later` 이중 라이선스를 따른다. 인용 메타데이터(`CITATION.cff`, `.zenodo.json`)는 `v1.0.0` 릴리스에 함께 패키징된다.

## 저자 정보

**교신 저자**
강준희, 부산대학교 나노에너지공학과 데이터인텔리전스 연구실, 부산 46241, 대한민국. E-mail: j.kang@pusan.ac.kr

**저자**
이휘열, 부산대학교 나노에너지공학과 데이터인텔리전스 연구실, 부산 46241, 대한민국.

**이해충돌 선언**
저자들은 이해충돌이 없음을 선언한다.

## 감사의 글

소프트웨어 테스트 과정에서 피드백을 제공한 부산대학교 데이터인텔리전스 연구실 구성원들에게 감사드린다. 본 연구는 외부 연구비 지원 없이 수행되었다.

## 참고문헌

(1) Larsen, A. H.; Mortensen, J. J.; Blomqvist, J.; Castelli, I. E.; Christensen, R.; Dułak, M.; Friis, J.; Groves, M. N.; Hammer, B.; Hargus, C.; Hermes, E.; Jennings, P. C.; Jensen, P. B.; Kermode, J. R.; Kitchin, J. R.; Kolsbjerg, E. L.; Kubal, J.; Kaasbjerg, K.; Lysgaard, S.; Maronsson, J. B.; Maxson, T.; Olsen, T.; Pastewka, L.; Peterson, A. A.; Rostgaard, C.; Schiøtz, J.; Schütt, O.; Strange, M.; Thygesen, K. S.; Vegge, T.; Vilhelmsen, L. B.; Walter, M.; Zeng, Z.; Jacobsen, K. W. The atomic simulation environment—a Python library for working with atoms. *J. Phys.: Condens. Matter* **2017**, *29* (27), 273002. DOI: 10.1088/1361-648X/aa680e.

(2) Ong, S. P.; Richards, W. D.; Jain, A.; Hautier, G.; Kocher, M.; Cholia, S.; Gunter, D.; Chevrier, V. L.; Persson, K. A.; Ceder, G. Python Materials Genomics (pymatgen): A robust, open-source python library for materials analysis. *Comput. Mater. Sci.* **2013**, *68*, 314–319. DOI: 10.1016/j.commatsci.2012.10.028.

(3) Momma, K.; Izumi, F. VESTA 3 for three-dimensional visualization of crystal, volumetric and morphology data. *J. Appl. Crystallogr.* **2011**, *44* (6), 1272–1276. DOI: 10.1107/S0021889811038970.

(4) Stukowski, A. Visualization and analysis of atomistic simulation data with OVITO–the Open Visualization Tool. *Model. Simul. Mater. Sci. Eng.* **2010**, *18* (1), 015012. DOI: 10.1088/0965-0393/18/1/015012.

(5) Hanwell, M. D.; Curtis, D. E.; Lonie, D. C.; Vandermeersch, T.; Zurek, E.; Hutchison, G. R. Avogadro: an advanced semantic chemical editor, visualization, and analysis platform. *J. Cheminform.* **2012**, *4* (1), 17. DOI: 10.1186/1758-2946-4-17.

(6) Humphrey, W.; Dalke, A.; Schulten, K. VMD: Visual molecular dynamics. *J. Mol. Graphics* **1996**, *14* (1), 33–38. DOI: 10.1016/0263-7855(96)00018-5.

(7) Pettersen, E. F.; Goddard, T. D.; Huang, C. C.; Meng, E. C.; Couch, G. S.; Croll, T. I.; Morris, J. H.; Ferrin, T. E. UCSF ChimeraX: Structure visualization for researchers, educators, and developers. *Protein Sci.* **2021**, *30* (1), 70–82. DOI: 10.1002/pro.3943.

(8) Hanson, R. M. Jmol – a paradigm shift in crystallographic visualization. *J. Appl. Crystallogr.* **2010**, *43* (5), 1250–1260. DOI: 10.1107/S0021889810030256.

(9) Schrödinger, LLC. *The PyMOL Molecular Graphics System*; Schrödinger, LLC: New York, NY. http://www.pymol.org (accessed Dec 2026).

(10) Blender Online Community. *Blender - a 3D modelling and rendering package*; Blender Foundation, Blender Institute: Amsterdam. https://www.blender.org (accessed Dec 2026).

(11) Johnston, B.; et al. BradyAJohnston/MolecularNodes (v520.3.0); Zenodo, **2026**. DOI: 10.5281/zenodo.6540846.

(12) Wang, X. *Beautiful Atoms (batoms)*; GitHub. https://github.com/beautiful-atoms/beautiful-atoms (accessed Dec 2026).

(13) Harris, C. R.; Millman, K. J.; van der Walt, S. J.; Gommers, R.; Virtanen, P.; Cournapeau, D.; Wieser, E.; Taylor, J.; Berg, S.; Smith, N. J.; Kern, R.; Picus, M.; Hoyer, S.; van Kerkwijk, M. H.; Brett, M.; Haldane, A.; del Río, J. F.; Wiebe, M.; Peterson, P.; Gérard-Marchant, P.; Sheppard, K.; Reddy, T.; Weckesser, W.; Abbasi, H.; Gohlke, C.; Oliphant, T. E. Array programming with NumPy. *Nature* **2020**, *585* (7825), 357–362. DOI: 10.1038/s41586-020-2649-2.

(14) Anthropic. *Model Context Protocol Specification*. https://modelcontextprotocol.io (accessed Dec 2026).

(15) OVITO GmbH. *ovito-mcp: Model Context Protocol Server for OVITO Pro*; PyPI. https://pypi.org/project/ovito-mcp/ (accessed Dec 2026).

(16) Sigg, C.; Weyrich, T.; Botsch, M.; Groß, M. H. GPU-Based Ray-Casting of Quadratic Surfaces. In *Eurographics Symposium on Point-Based Graphics*; Eurographics Association: Aire-la-Ville, Switzerland, **2006**; pp 59–65. DOI: 10.2312/SPBG/SPBG06/059-065.

(17) Mara, M.; McGuire, M. 2D Polyhedral Bounds of a Clipped, Perspective-Projected 3D Sphere. *J. Comput. Graph. Tech.* **2013**, *2* (2), 70–83. http://jcgt.org/published/0002/02/05/.

(18) Tarini, M.; Cignoni, P.; Montani, C. Ambient Occlusion and Edge Cueing for Enhancing Real Time Molecular Visualization. *IEEE Trans. Vis. Comput. Graph.* **2006**, *12* (5), 1237–1244. DOI: 10.1109/TVCG.2006.115.

(19) Virtanen, P.; Gommers, R.; Oliphant, T. E.; Haberland, M.; Reddy, T.; Cournapeau, D.; Burovski, E.; Peterson, P.; Weckesser, W.; Bright, J.; van der Walt, S. J.; Brett, M.; Wilson, J.; Millman, K. J.; Mayorov, N.; Nelson, A. R. J.; Jones, E.; Kern, R.; Larson, E.; Carey, C. J.; Polat, İ.; Feng, Y.; Moore, E. W.; VanderPlas, J.; Laxalde, D.; Perktold, J.; Cimrman, R.; Henriksen, I.; Quintero, E. A.; Harris, C. R.; Archibald, A. M.; Ribeiro, A. H.; Pedregosa, F.; van Mulbregt, P.; et al. SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nat. Methods* **2020**, *17* (3), 261–272. DOI: 10.1038/s41592-019-0686-2.

(20) Lorensen, W. E.; Cline, H. E. Marching cubes: A high resolution 3D surface construction algorithm. *ACM SIGGRAPH Comput. Graph.* **1987**, *21* (4), 163–169. DOI: 10.1145/37401.37422.

(21) Kresse, G.; Furthmüller, J. Efficient iterative schemes for ab initio total-energy calculations using a plane-wave basis set. *Phys. Rev. B* **1996**, *54* (16), 11169–11186. DOI: 10.1103/PhysRevB.54.11169.

(22) Son, M. G.; Shin, H.; Chun, H.; Kang, J. Unveiling the Local Strain-Induced Structural Degradation Mechanisms in Li Excess Manganese Cathodes. *Chem. Mater.* **2024**, *36* (22), 11065–11074. DOI: 10.1021/acs.chemmater.4c01879.

(23) Cordero, B.; Gómez, V.; Platero-Prats, A. E.; Revés, M.; Echeverría, J.; Cremades, E.; Barragán, F.; Álvarez, S. Covalent radii revisited. *Dalton Trans.* **2008**, (21), 2832–2838. DOI: 10.1039/b801115j.

(24) Bondi, A. van der Waals Volumes and Radii. *J. Phys. Chem.* **1964**, *68* (3), 441–451. DOI: 10.1021/j100785a001.

(25) Mantina, M.; Chamberlin, A. C.; Valero, R.; Cramer, C. J.; Truhlar, D. G. Consistent van der Waals Radii for the Whole Main Group. *J. Phys. Chem. A* **2009**, *113* (19), 5806–5812. DOI: 10.1021/jp8111556.

(26) Álvarez, S. A cartography of the van der Waals territories. *Dalton Trans.* **2013**, *42* (24), 8617–8636. DOI: 10.1039/c3dt50599e.

(27) Yang, Y.; Lee, S.; Kang, J. Unveiling the critical role of strain-induced local structure changes in Co–N4 single-atom catalysts for enhanced oxygen reduction and evolution reactions. *Nanoscale* **2026**, *18* (16), 8720–8730. DOI: 10.1039/d5nr04959h.

(28) Park, S.; Kang, J. Unveiling the atomic scale synthesis dynamics of lithium thiophosphate electrolytes via machine learning interatomic potentials. *Chem. Eng. J.* **2026**, *549*, 183130. DOI: 10.1016/j.cej.2026.183130.

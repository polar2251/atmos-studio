"""Non-modal QA Showcase & File Guide browser for local debugging / feature testing.

Discovers test fixtures inside ``examples/_debug_qa/`` (plus linked built-in specimens) across
development and PyInstaller standalone bundles. When ``examples/_debug_qa/`` is absent,
:func:`has_qa_showcase` returns ``False`` so menus stay clean without dead entries.
"""

from __future__ import annotations

from dataclasses import dataclass
import html
from pathlib import Path
import sys
from typing import Callable, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .edit_widgets import CHIP_BG, _action_button, _shrinkable
from .theme import PALETTE
from .widgets import StyledComboBox

_QA_QSS = (
    f"QWidget#QaShowcaseWindow {{ background-color: {PALETTE['bg']}; color: {PALETTE['text']}; }}"
    f"QLabel#QaTitle {{ color: {PALETTE['text']}; font-size: 14px; font-weight: 700; }}"
    f"QLabel#QaSubtitle {{ color: {PALETTE['text_muted']}; font-size: 11px; }}"
    f"QLabel#QaBadge {{ color: {PALETTE['accent_text']}; background-color: {CHIP_BG}; "
    f"border: 1px solid {PALETTE['border_accent']}; border-radius: 6px; padding: 2px 8px; font-size: 11px; font-weight: 600; }}"
    f"QListWidget#QaList {{ background-color: {PALETTE['well']}; color: {PALETTE['text']}; "
    f"border: 1px solid {PALETTE['border']}; border-radius: 8px; padding: 4px; outline: 0; }}"
    f"QListWidget#QaList::item {{ padding: 6px 8px; border-radius: 5px; }}"
    f"QListWidget#QaList::item:selected {{ background-color: {CHIP_BG}; color: {PALETTE['accent_text']}; "
    f"border: 1px solid {PALETTE['border_accent']}; }}"
    f"QListWidget#QaList::item:hover {{ background-color: {PALETTE['surface']}; }}"
    f"QTextBrowser#QaGuide {{ background-color: {PALETTE['well']}; color: {PALETTE['text']}; "
    f"border: 1px solid {PALETTE['border']}; border-radius: 8px; padding: 10px; }}"
    f"QLabel#QaStatus {{ color: {PALETTE['text_muted']}; font-size: 11px; }}"
)


@dataclass(frozen=True)
class QaShowcaseEntry:
    """One interactive QA sample and its step-by-step Korean verification guide."""

    key: str
    title: str
    category: str
    rel_path: str  # relative to examples/ (empty string = tool-only workflow without loading a file)
    summary: str
    steps: tuple[str, ...]
    module_key: str | None = None
    drawer_tab: str | None = None  # "atoms" | "probes" | "plot" | "frames"
    slab_mode: str | None = None  # "element" | "bulk"


QA_SHOWCASE_ENTRIES: tuple[QaShowcaseEntry, ...] = (
    QaShowcaseEntry(
        key="01_scalars_probes",
        title="01 · CO+OH / Pt(111) 스칼라·프로브·내보내기",
        category="Slice 1A · Data",
        rel_path="_debug_qa/01_pt111_co_oh_scalars_forces.extxyz",
        summary="Bader 전하·힘·스핀·배위수 컬러맵, Atoms 표 필터링, 1급 Probes(거리/기울기), POSCAR Selective dynamics 내보내기 확인용 시편.",
        steps=(
            "오른쪽 상단 '+' 또는 모듈에서 'Pipeline & Vectors'를 열고 Color by Property에서 bader_charge(발산 컬러맵), fnorm, magmom, cn을 전환해보세요.",
            "하단 Data Drawer(Ctrl+J) → Atoms 탭에서 Cart/Frac 전환, 필터창에 'bader_charge < -0.5' 또는 'elem=O & cn<3' 입력, Ctrl+C(TSV 복사)를 확인하세요.",
            "C와 O 원자를 선택 → Probes 탭에서 '+ Add from Selection'(거리)과 '+ Tilt'(표면 법선 기울기) 추가 후 Pin 체크 → View에서 Boundary를 -0.1..1.1로 넓혀도 선택·측정이 유지되는지 확인하세요.",
            "Ctrl+Shift+E(Export Structure)로 POSCAR 내보내기 시 FixAtoms(Selective dynamics)가 포함되는지 확인하세요.",
        ),
        module_key="pipeline_properties",
        drawer_tab="atoms",
    ),
    QaShowcaseEntry(
        key="02_uid_trajectory",
        title="02 · 8프레임 순열 궤적 (UID 추적 · 변위 · MSD)",
        category="Slice 1A / 3 · Trajectory",
        rel_path="_debug_qa/02_permuted_uid_trajectory_8frames.extxyz",
        summary="홀수 프레임마다 흡착물 배열 순서가 섞이지만 id가 보존되는 8프레임 궤적. UID 추적, 변위 벡터, FFT-MSD 테스트용.",
        steps=(
            "0프레임에서 흡착물 C–O를 선택하고 개별 색상 지정 + Probes에서 Tilt를 Pin한 뒤 Space 키로 궤적을 재생해 선택/측정이 엉뚱한 원자로 튀지 않는지 확인하세요.",
            "하단 Frames 탭에서 프레임별 에너지/셀 요약을 확인하고 행을 더블클릭해 점프해보세요.",
            "Analysis & Plots 모듈을 열어 Displacement(기준 프레임 대비 변위 화살표)와 MSD(Mean Squared Displacement) 곡선을 계산한 뒤 Plot 탭에서 '↗ Window'로 독립 창을 띄워 휠 줌/드래그 팬을 테스트하세요.",
        ),
        module_key="analysis_plots",
        drawer_tab="frames",
    ),
    QaShowcaseEntry(
        key="03_cu500_strain_rdf",
        title="03 · Cu 500원자 변형률 (RDF · a-CNA · Cycles GN)",
        category="Slice 3 · Analysis",
        rel_path="_debug_qa/03_cu500_strain_gn_colorby.extxyz",
        summary="500원자 FCC Cu 초격자에 방사형 vol_strain(NaN 3개 포함)이 들어있는 대용량 색칠·구조분석 시편.",
        steps=(
            "Analysis & Plots 모듈에서 RDF(g(r))와 CN Histogram을 실행하고, Plot 막대/구간을 클릭해 3D 뷰포트와 실시간 Brushing 연동을 확인하세요.",
            "같은 모듈에서 a-CNA(Adaptive Common Neighbor Analysis)를 실행해 FCC/HCP/BCC/Other 구조 분류와 Color by 결과를 확인하세요.",
            "Pipeline & Vectors에서 Color by = vol_strain을 선택해 NaN 3개 원자가 회색(#7A8594)으로 안전하게 표시되는지와 Cycles 고속 단일 머티리얼(GN atom_rgba) 렌더를 확인하세요.",
        ),
        module_key="analysis_plots",
        drawer_tab="plot",
    ),
    QaShowcaseEntry(
        key="04_tio2_oxide_slab",
        title="04 · Rutile TiO2 벌크 (산화물 Slab Builder · 다면체)",
        category="Slab Builder · Oxide",
        rel_path="_debug_qa/04_tio2_rutile_polyhedra_boundary.cif",
        summary="Tetragonal Rutile TiO2(P4_2/mnm, #136) 벌크. 산화물 면(BFDH)/종단 분석 및 슬랩 절단 + 다면체 테스트에 최적.",
        steps=(
            "Cell & Edit 모듈 → Build Operations → Slab Builder('From Bulk')에서 'Analyze' 버튼을 클릭하세요.",
            "공간군 P4_2/mnm (#136)과 BFDH 1순위 면 (110) (d=3.25 Å), 그리고 'T0: O-top · Symmetric' 대칭 종단이 자동 검출되는지 확인하세요.",
            "'Auto ≥ min size = 10.0 Å', 'Fix bottom = 2'로 설정해 하단 실시간 프리뷰(O2Ti(110) · 192 atoms)를 확인한 뒤 'Cleave to New Tab'을 눌러 새 탭에 화학량론 TiO2(110) 슬랩이 생성되는지 확인하세요.",
            "Bonds & Polyhedra 모듈에서 TiO6 다면체 표시와 View의 Boundary(-0.1..1.1) 확장도 함께 점검하세요.",
        ),
        module_key="structure_edit",
        slab_mode="bulk",
    ),
    QaShowcaseEntry(
        key="05_project_pipeline",
        title="05 · 단일 프로젝트 (.atmos.json · 파이프라인 · 컬러바)",
        category="Slice 1B · Project",
        rel_path="_debug_qa/05_slice1b_pipeline_colorby_probes.atmos.json",
        summary="Compute(z_rel) + Select(@adsorbate) + Color by bader_charge + 드래그된 컬러바 + 고정 Probes + ATMOS Signature가 통합된 프로젝트 파일.",
        steps=(
            "열기 즉시 좌측으로 이동된 컬러바, 고정된 C–O/Pt–C 거리 주석, bader_charge 색칠이 원상태로 복원되는지 확인하세요.",
            "Pipeline & Vectors 모듈에서 Compute/Select 스텝을 켜고 끄며 비파괴 파이프라인 동작을 확인하세요.",
            "컬러바나 범례를 마우스로 드래그해 옮긴 뒤 Ctrl+S로 저장·재오픈 시 위치가 유지되는지 테스트하세요.",
        ),
        module_key="pipeline_properties",
    ),
    QaShowcaseEntry(
        key="06_finish_frosted",
        title="06 · ATMOS Frosted 질감 (반투명 서리 유리)",
        category="Finishes",
        rel_path="_debug_qa/06_finish_atmos_frosted.atmos.json",
        summary="실제 Transmission + IOR 기반 반투명 서리 유리/에어로겔 셰이더 시편.",
        steps=(
            "Appearance & Cutaway 모듈에서 현재 질감(ATMOS Frosted)을 확인하고 Render(Cycles)로 반투명 서리 유리 질감을 확인하세요.",
            "다른 질감(Clay, Haze, Ink, Signature)으로 전환하거나 상단 More(...) → Reset Scene(Ctrl+Shift+R)으로 원복을 테스트하세요.",
        ),
        module_key="appearance_overrides",
    ),
    QaShowcaseEntry(
        key="07_finish_haze",
        title="07 · ATMOS Haze 질감 (대기 산란 림)",
        category="Finishes",
        rel_path="_debug_qa/07_finish_atmos_haze.atmos.json",
        summary="가장자리가 대기 산란처럼 부드럽게 강조되는 ATMOS Haze 셰이더 시편(흡착물 강조에 적합).",
        steps=(
            "뷰포트 또는 Cycles 렌더에서 흡착물 가장자리 림 하이라이트 효과를 확인하세요.",
            "특정 원자만 선택해 Context Card에서 부분 질감/색상 오버라이드를 적용해보세요.",
        ),
        module_key="appearance_overrides",
    ),
    QaShowcaseEntry(
        key="08_finish_ink",
        title="08 · ATMOS Ink 질감 (학술 일러스트 윤곽선)",
        category="Finishes",
        rel_path="_debug_qa/08_finish_atmos_ink.atmos.json",
        summary="소프트 매트 표면과 정교한 다크 잉크 윤곽선이 결합된 학술 도식용 질감 시편.",
        steps=(
            "화이트 배경(상단 배경 도트)으로 전환하고 Cycles 렌더로 논문 도식 스타일 윤곽선을 확인하세요.",
        ),
        module_key="appearance_overrides",
    ),
    QaShowcaseEntry(
        key="09_finish_signature",
        title="09 · ATMOS Signature 질감 (금속 Brushed + 비금속 Haze)",
        category="Finishes",
        rel_path="_debug_qa/09_finish_atmos_signature.atmos.json",
        summary="금속(Pt)은 브러시드 메탈, 비금속 흡착물(C, O, H)은 Haze로 자동 페어링되는 시그니처 질감.",
        steps=(
            "Cycles 렌더에서 Pt 슬랩의 금속 광택과 상단 CO/OH 흡착물의 부드러운 Haze 대비를 확인하세요.",
        ),
        module_key="appearance_overrides",
    ),
    QaShowcaseEntry(
        key="10_finish_clay",
        title="10 · Core Clay 질감 (무광 세라믹 · 접촉 AO)",
        category="Finishes",
        rel_path="_debug_qa/10_finish_clay.atmos.json",
        summary="3D 미세 입자 요철과 깊은 접촉 AO가 살아있는 기본 무광 세라믹 질감.",
        steps=(
            "Cycles 렌더에서 원자 접촉 부위의 자연스러운 음영(AO)과 무광 세라믹 표면감을 확인하세요.",
        ),
        module_key="appearance_overrides",
    ),
    QaShowcaseEntry(
        key="11_edit_journal",
        title="11 · L1 편집 저널 + Selective Dynamics 프로젝트",
        category="Slice 2B · Cell & Edit",
        rel_path="_debug_qa/11_slice2b_edited_co_pt_fixed.atmos.json",
        summary="하단 2층 고정 + O 추가 + 진공 +4 Å 3개 편집이 기록된 L1 저널 프로젝트. G Move / B Build / Undo / ASE 내보내기 테스트.",
        steps=(
            "열기 직후 뷰포트 좌상단 'EDITING · 3 ops' 칩과 하단 2층 고정 마커를 확인하세요.",
            "좌측 툴 레일에서 G(Move)로 원자 선택 후 3D 기즈모 드래그 또는 B(Build)로 원자 추가/치환/삭제를 시도한 뒤 Ctrl+Z 통합 Undo/Redo를 확인하세요.",
            "Cell & Edit → Build Operations에서 'Export Edit Script (.py)...'로 재현 가능한 ASE 스크립트 생성을 확인하세요.",
        ),
        module_key="structure_edit",
    ),
    QaShowcaseEntry(
        key="11b_exported_poscar",
        title="11b · Selective Dynamics 내보내기 결과 (POSCAR)",
        category="Slice 2B · Cell & Edit",
        rel_path="_debug_qa/11_slice2b_exported_selective_dynamics.vasp",
        summary="Selective dynamics(F F F / T T T)가 포함된 VASP POSCAR 라운드트립 확인용 파일.",
        steps=(
            "Cell & Edit → Constraints 배지에 고정 원자 수('18 fixed')가 자동으로 읽어와지는지 확인하세요.",
            "'Fix Bottom N Layers', 'Fix Selected', 'Clear All Fixed' 버튼 동작을 점검하세요.",
        ),
        module_key="structure_edit",
    ),
    QaShowcaseEntry(
        key="12_lmo_crystallography",
        title="12 · Li2MnO3 (C2/m) 결정학 · 격자면 · 다면체 왜곡",
        category="Slice 2A · Crystallography",
        rel_path="_debug_qa/12_slice2a_lmo_c2m_planes.atmos.json",
        summary="단사정 Li2MnO3(C2/m, #12)에 (001)·(110) 반투명 격자면과 MnO6 다면체가 설정된 결정학·격자면·다면체 기능 검증 시편.",
        steps=(
            "Crystallography 모듈에서 Symmetry & Wyckoff(6개 궤도 클릭 선택, Apply Wyckoff as Site Labels, To Primitive/Conventional)를 테스트하세요.",
            "Lattice Planes (hkl)에서 실시간 d-간격 확인 및 ⊥ 버튼으로 해당 면 수직 카메라 정렬을 테스트하세요.",
            "Bonds & Polyhedra 모듈에서 MnO6 다면체 왜곡 표(<l>, D, <λ>, σ², V, ECoN) 클릭 선택 및 CSV 내보내기를 확인하세요.",
        ),
        module_key="crystallography",
    ),
    QaShowcaseEntry(
        key="13_locpot_workfunction",
        title="13 · Pt 슬랩 LOCPOT (2D 단면 · 평면 평균 · 일함수 Φ)",
        category="Slice 2A · Volumetric",
        rel_path="_debug_qa/LOCPOT_13_slice2a_pt_slab",
        summary="4층 Pt 슬랩 + 진공 14 Å 합성 LOCPOT(V_vac = 4.850 eV). 2D 단면 히트맵 및 일함수 Φ 계산 확인용.",
        steps=(
            "Volumetric Grids 모듈에서 2D Slice(a/b/c 및 (hkl) 단면 히트맵 + PNG 저장)를 확인하세요.",
            "Planar / Φ 섹션에서 Fermi energy E_F = -0.35 eV를 입력해 일함수 Φ = 5.200 eV 계산과 거시 평균 곡선(Plot 탭 + '↗ Window' 독립 창)을 확인하세요.",
        ),
        module_key="volumetric",
        drawer_tab="plot",
    ),
    QaShowcaseEntry(
        key="14_mol_builder_mace",
        title="14 · CH3OH / Cu(111) 분자 빌더 · Smart Cap H · MACE 완화",
        category="Slice 2C · Molecular Builder",
        rel_path="01_adsorbate_spotlight_CH3OH_Cu111.vasp",
        summary="Cu(111) 위 메탄올 흡착 구조. 조각/전해질 흡착, Smart Cap H(금속 결합 원자 자동 제외), SMILES→3D, Declash/MACE 완화 테스트.",
        steps=(
            "Molecular Builder 모듈에서 카테고리(Electrolytes/Catalysis)로 CO, EC, PF6 등을 검색해 Adsorb(top/bridge/hollow) 또는 New Tab을 테스트하세요.",
            "CH3OH의 O 원자를 선택해 Cap H (Preview) 시 금속-결합 O가 안전하게 제외되는지 확인하고, SMILES(예: CCO) → 3D 삽입도 테스트하세요.",
            "Quick Clean & Relax에서 Declash(Built-in) 또는 MACE(로컬 파인튜닝 .model/.pt Browse 포함) 완화를 실행하고, 'Slab Builder →' 버튼으로 바로 슬랩 빌더로 점프해보세요.",
        ),
        module_key="mol_builder",
    ),
    QaShowcaseEntry(
        key="15_neb_plot_window",
        title="15 · O/Ag(111) 5프레임 NEB (장벽 곡선 · 독립 인터랙티브 창)",
        category="Slice 3 · Analysis & Plot",
        rel_path="05_neb_diffusion_5frames.xyz",
        summary="5프레임 표면 확산 NEB 궤적. NEB 에너지 장벽 플롯, 새 창('↗ Window') 줌/팬, 플롯 클릭 → 3D 프레임 점프 확인용.",
        steps=(
            "Analysis & Plots 모듈에서 'Open in new window' 체크(또는 Plot 탭 '↗ Window' 클릭) 후 NEB Curve를 계산하세요.",
            "독립 Plot 창에서 마우스 휠 줌(Shift=X축, Ctrl=Y축), 드래그 팬, 더블클릭/Reset View, 커서 스냅 수치 표시를 확인하세요.",
            "NEB 곡선 위 이미지 포인트를 클릭할 때 메인 3D 뷰포트가 해당 프레임으로 즉시 이동하는지 확인하세요.",
            "상단 비교 아이콘(Split Compare)을 켜고 좌/우 뷰포트 동시 회전 싱크(Sync)도 함께 테스트하세요.",
        ),
        module_key="analysis_plots",
        drawer_tab="plot",
    ),
    QaShowcaseEntry(
        key="16_element_slab_scratch",
        title="16 · 원소 슬랩 처음부터 만들기 (파일 없이 바로 시작)",
        category="Slab Builder · Element",
        rel_path="",
        summary="30종 원소(FCC/BCC/HCP/Diamond)의 격자상수·면·자동 크기·직교 셀·하단 고정 슬랩을 파일 없이 바로 생성합니다.",
        steps=(
            "아래 'Open + Guide Module'을 누르면 Cell & Edit의 Slab Builder('Element') 탭이 바로 열립니다.",
            "Pt(FCC) 격자상수를 PBE 값(3.970 Å)으로 바꾸고 'Auto ≥ min size = 10.0 Å', 'Fix bottom = 2', 'Orthogonal' 체크 후 실시간 프리뷰를 확인하고 'Build Slab → New Tab'을 누르세요.",
            "Ru(HCP)로 바꿔 a, c 두 격자상수 편집과 (0001)/(10-10) 면을 테스트하고, Fe(BCC) (110) Orthogonal 셀도 확인해보세요.",
        ),
        module_key="structure_edit",
        slab_mode="element",
    ),
)


def _example_search_roots() -> list[Path]:
    roots: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(Path(meipass) / "examples")
    exe_dir = Path(sys.executable).resolve().parent
    roots.extend(
        [
            exe_dir / "_internal" / "examples",
            exe_dir / "examples",
            Path(__file__).resolve().parents[2] / "examples",
        ]
    )
    if not getattr(sys, "frozen", False):
        roots.append(Path.cwd() / "examples")
    dedup: list[Path] = []
    seen: set[str] = set()
    for r in roots:
        key = str(r).lower()
        if key not in seen:
            seen.add(key)
            dedup.append(r)
    return dedup


def _find_examples_root_with_qa(search_roots: Sequence[Path] | None = None) -> Path | None:
    roots = list(search_roots) if search_roots is not None else _example_search_roots()
    for root in roots:
        if (root / "_debug_qa").is_dir():
            return root
    return None


def find_debug_qa_dir(search_roots: Sequence[Path] | None = None) -> Path | None:
    """Return the ``examples/_debug_qa`` folder if present in this installation, else ``None``."""
    root = _find_examples_root_with_qa(search_roots)
    return (root / "_debug_qa") if root is not None else None


def resolve_qa_entry_path(entry: QaShowcaseEntry, search_roots: Sequence[Path] | None = None) -> Path | None:
    """Resolve *entry.rel_path* to an existing file on disk (``None`` for tool-only entries or missing files)."""
    if not entry.rel_path:
        return None
    roots = list(search_roots) if search_roots is not None else _example_search_roots()
    for root in roots:
        cand = root / entry.rel_path
        if cand.is_file():
            return cand
    return None


def discover_qa_showcase_entries(
    search_roots: Sequence[Path] | None = None,
) -> list[tuple[QaShowcaseEntry, Path | None]]:
    """Return available QA showcase entries resolved against the single root holding ``_debug_qa``."""
    qa_root = _find_examples_root_with_qa(search_roots)
    if qa_root is None:
        return []
    found: list[tuple[QaShowcaseEntry, Path | None]] = []
    has_qa_file = False
    for entry in QA_SHOWCASE_ENTRIES:
        if not entry.rel_path:
            found.append((entry, None))
            continue
        cand = qa_root / entry.rel_path
        if cand.is_file():
            found.append((entry, cand))
            if entry.rel_path.startswith("_debug_qa/"):
                has_qa_file = True
    return found if has_qa_file else []


def has_qa_showcase(search_roots: Sequence[Path] | None = None) -> bool:
    """True when local/bundled ``examples/_debug_qa`` exists with at least one openable ``_debug_qa`` fixture."""
    return bool(discover_qa_showcase_entries(search_roots))


class QaShowcaseWindow(QWidget):
    """Floating non-modal QA Showcase & Korean File Guide browser."""

    open_entry_requested = Signal(object, object, bool, bool)  # (QaShowcaseEntry, Path|None, new_tab, reveal_module)
    open_folder_requested = Signal(object)  # Path
    closed = Signal()

    def __init__(
        self,
        entries: Sequence[tuple[QaShowcaseEntry, Path | None]],
        qa_dir: Path | None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setObjectName("QaShowcaseWindow")
        self.setWindowTitle("ATMOS — QA Showcase & File Guide")
        self.resize(860, 560)
        self.setMinimumSize(620, 420)
        self.setStyleSheet(_QA_QSS)

        self._all_entries: list[tuple[QaShowcaseEntry, Path | None]] = list(entries)
        self._filtered: list[tuple[QaShowcaseEntry, Path | None]] = []
        self._qa_dir = qa_dir

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        # Header
        hdr = QHBoxLayout()
        hdr.setSpacing(8)
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        lbl_title = QLabel("QA Showcase & File Guide")
        lbl_title.setObjectName("QaTitle")
        lbl_sub = QLabel("파일을 선택해 기능별 체크리스트를 보면서 바로 열어 테스트하세요 (창을 옆에 띄워두고 사용 가능)")
        lbl_sub.setObjectName("QaSubtitle")
        title_box.addWidget(lbl_title)
        title_box.addWidget(lbl_sub)
        hdr.addLayout(title_box, 1)
        self.btn_open_folder = _action_button("Open _debug_qa Folder", "Open examples/_debug_qa in file explorer", tonal=False)
        self.btn_open_folder.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.btn_open_folder.setEnabled(qa_dir is not None and qa_dir.is_dir())
        self.btn_open_folder.clicked.connect(lambda _c=False: qa_dir and self.open_folder_requested.emit(qa_dir))
        hdr.addWidget(self.btn_open_folder)
        root.addLayout(hdr)

        # Filter row
        filt = QHBoxLayout()
        filt.setSpacing(6)
        self.edit_search = QLineEdit()
        self.edit_search.setPlaceholderText("검색 (예: TiO2, NEB, MACE, LOCPOT, Slab, Frosted, RDF...)")
        self.edit_search.setClearButtonEnabled(True)
        self.combo_cat = StyledComboBox()
        self.combo_cat.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_cat.setMinimumContentsLength(12)
        self.combo_cat.addItem("All Categories", "")
        cats = list(dict.fromkeys(e.category for e, _p in self._all_entries))
        for cat in cats:
            self.combo_cat.addItem(cat, cat)
        filt.addWidget(self.edit_search, 3)
        filt.addWidget(self.combo_cat, 2)
        root.addLayout(filt)

        # Main splitter: Left list | Right guide card
        split = QSplitter(Qt.Orientation.Horizontal, self)
        self.list_entries = QListWidget(split)
        self.list_entries.setObjectName("QaList")
        self.list_entries.setMinimumWidth(240)
        self.list_entries.setAlternatingRowColors(False)

        right = QWidget(split)
        rv = QVBoxLayout(right)
        rv.setContentsMargins(6, 0, 0, 0)
        rv.setSpacing(6)

        badge_row = QHBoxLayout()
        badge_row.setSpacing(6)
        self.lbl_cat_badge = QLabel("")
        self.lbl_cat_badge.setObjectName("QaBadge")
        self.lbl_file_path = QLabel("")
        self.lbl_file_path.setObjectName("QaSubtitle")
        self.lbl_file_path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        _shrinkable(self.lbl_file_path)
        badge_row.addWidget(self.lbl_cat_badge)
        badge_row.addWidget(self.lbl_file_path, 1)
        rv.addLayout(badge_row)

        self.txt_guide = QTextBrowser(right)
        self.txt_guide.setObjectName("QaGuide")
        self.txt_guide.setOpenExternalLinks(False)
        rv.addWidget(self.txt_guide, 1)

        act_row = QHBoxLayout()
        act_row.setSpacing(6)
        self.btn_open_and_guide = _action_button(
            "Open + Show Module",
            "Open this file and reveal the matching inspector module / drawer for testing",
            tonal=True,
        )
        self.btn_open_cur = _action_button("Open", "Open in the current document tab", tonal=False)
        self.btn_open_tab = _action_button("Open in New Tab", "Open alongside existing tabs (for Compare / multi-tab QA)", tonal=False)
        for b in (self.btn_open_and_guide, self.btn_open_cur, self.btn_open_tab):
            b.setAutoDefault(False)
        act_row.addWidget(self.btn_open_and_guide, 2)
        act_row.addWidget(self.btn_open_cur, 1)
        act_row.addWidget(self.btn_open_tab, 1)
        rv.addLayout(act_row)

        split.addWidget(self.list_entries)
        split.addWidget(right)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 3)
        split.setSizes([320, 520])
        root.addWidget(split, 1)

        self.lbl_status = QLabel("항목을 더블클릭하거나 'Open + Show Module'을 눌러 바로 테스트할 수 있습니다.")
        self.lbl_status.setObjectName("QaStatus")
        root.addWidget(self.lbl_status)

        # Wiring
        self.edit_search.textChanged.connect(lambda _t: self._refill())
        self.combo_cat.currentIndexChanged.connect(lambda _i: self._refill())
        self.list_entries.currentRowChanged.connect(self._on_row_changed)
        self.list_entries.itemDoubleClicked.connect(lambda _it: self._emit_open(new_tab=False, reveal=True))
        self.btn_open_and_guide.clicked.connect(lambda _c=False: self._emit_open(new_tab=False, reveal=True))
        self.btn_open_cur.clicked.connect(lambda _c=False: self._emit_open(new_tab=False, reveal=False))
        self.btn_open_tab.clicked.connect(lambda _c=False: self._emit_open(new_tab=True, reveal=True))

        self._refill()

    def _refill(self) -> None:
        q = self.edit_search.text().strip().lower()
        cat = str(self.combo_cat.currentData() or "")
        self._filtered = []
        self.list_entries.blockSignals(True)
        self.list_entries.clear()
        for entry, path in self._all_entries:
            if cat and entry.category != cat:
                continue
            hay = f"{entry.title} {entry.category} {entry.rel_path} {entry.summary} {' '.join(entry.steps)}".lower()
            if q and q not in hay:
                continue
            self._filtered.append((entry, path))
            fname = path.name if path is not None else "Built-in Tool"
            item = QListWidgetItem(entry.title)
            item.setToolTip(f"{fname}\n{entry.summary}")
            self.list_entries.addItem(item)
        self.list_entries.blockSignals(False)
        if self._filtered:
            self.list_entries.setCurrentRow(0)
            self._on_row_changed(0)
        else:
            self._on_row_changed(-1)

    def current_selection(self) -> tuple[QaShowcaseEntry, Path | None] | None:
        row = self.list_entries.currentRow()
        if 0 <= row < len(self._filtered):
            return self._filtered[row]
        return None

    def _on_row_changed(self, row: int) -> None:
        sel = self.current_selection() if row >= 0 else None
        if sel is None:
            self.lbl_cat_badge.setText("")
            self.lbl_file_path.setText("")
            self.txt_guide.setHtml("<p style='color:#9AA5B1;'>일치하는 항목이 없습니다.</p>")
            for b in (self.btn_open_and_guide, self.btn_open_cur, self.btn_open_tab):
                b.setEnabled(False)
            return
        entry, path = sel
        self.lbl_cat_badge.setText(entry.category)
        self.lbl_file_path.setText(path.name if path is not None else "Built-in Tool (파일 불필요)")
        self.lbl_file_path.setToolTip(str(path) if path is not None else "")

        steps_html = "".join(
            f"<li style='margin-bottom:6px;'>{html.escape(step)}</li>" for step in entry.steps
        )
        mod_note = ""
        if entry.module_key:
            mod_note = (
                f"<p style='color:{PALETTE['accent_text']}; font-size:11px; margin-top:10px;'>"
                f"연동 모듈: <code>{html.escape(entry.module_key)}</code>"
                + (f" · 하단 드로어: <code>{html.escape(entry.drawer_tab)}</code>" if entry.drawer_tab else "")
                + "</p>"
            )
        body = (
            f"<h3 style='margin:0 0 6px 0; color:{PALETTE['text']};'>{html.escape(entry.title)}</h3>"
            f"<p style='color:{PALETTE['text_muted']}; margin:0 0 10px 0;'>{html.escape(entry.summary)}</p>"
            f"<div style='font-weight:600; color:{PALETTE['accent_text']}; margin-bottom:4px;'>확인 체크리스트</div>"
            f"<ol style='margin:4px 0 0 18px; padding:0; color:{PALETTE['text']};'>{steps_html}</ol>"
            f"{mod_note}"
        )
        self.txt_guide.setHtml(body)

        is_tool_only = path is None
        self.btn_open_and_guide.setEnabled(True)
        self.btn_open_and_guide.setText("Launch Tool" if is_tool_only else "Open + Show Module")
        self.btn_open_cur.setEnabled(not is_tool_only)
        self.btn_open_tab.setEnabled(not is_tool_only)

    def set_status(self, text: str) -> None:
        self.lbl_status.setText(str(text or ""))

    def _emit_open(self, *, new_tab: bool, reveal: bool) -> None:
        sel = self.current_selection()
        if sel is None:
            return
        entry, path = sel
        if path is None and not reveal:
            reveal = True
        self.open_entry_requested.emit(entry, path, bool(new_tab), bool(reveal))

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            if self.edit_search.hasFocus() and self.edit_search.text():
                self.edit_search.clear()
                return
            self.close()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:
        self.closed.emit()
        super().closeEvent(event)

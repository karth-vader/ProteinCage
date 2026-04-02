"""ProteinCage Streamlit Dashboard.

Interactive web interface for designing and exploring protein nanocages.

Launch::

    streamlit run apps/streamlit_app.py

"""

import json
import logging
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure the project root is on the Python path
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Page config
# ------------------------------------------------------------------

st.set_page_config(
    page_title="ProteinCage",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🧬 ProteinCage — Nanocage Design Pipeline")
st.markdown(
    "Design self-assembling protein nanocages from tetrahedral, octahedral, "
    "and icosahedral symmetry groups."
)

# ------------------------------------------------------------------
# Sidebar controls
# ------------------------------------------------------------------

with st.sidebar:
    st.header("Pipeline Parameters")

    symmetry_type = st.selectbox(
        "Symmetry type",
        ["tetrahedral", "octahedral", "icosahedral"],
        index=0,
    )

    helix_length = st.slider("Helix length (residues)", min_value=10, max_value=60, value=30, step=5)
    num_helices = st.slider("Number of helices", min_value=2, max_value=6, value=3)
    cage_radius = st.slider("Cage radius (Å)", min_value=20.0, max_value=120.0, value=50.0, step=5.0)
    bundle_radius = st.slider("Bundle radius (Å)", min_value=4.0, max_value=20.0, value=8.0, step=1.0)

    st.divider()

    st.subheader("Interface Thresholds")
    clash_cutoff = st.slider("Clash cutoff (Å)", min_value=1.0, max_value=4.0, value=2.0, step=0.1)
    min_contacts = st.slider("Min interface contacts", min_value=1, max_value=30, value=5)
    min_area = st.slider("Min interface area (Å²)", min_value=100, max_value=2000, value=400, step=50)

    st.divider()

    demo_mode = st.checkbox("Demo mode (fast, no ProteinMPNN)", value=True)
    skip_val = st.checkbox("Skip ESMFold validation", value=False)

    run_button = st.button("Run Pipeline", type="primary", use_container_width=True)

# ------------------------------------------------------------------
# Main content: tabs
# ------------------------------------------------------------------

tab_run, tab_structures, tab_sequences, tab_scores = st.tabs(
    ["Run", "Structures", "Sequences", "Scores & Rankings"]
)

# ---- Tab 1: Run -------------------------------------------------------
with tab_run:
    st.subheader("Pipeline Execution")

    if run_button:
        import yaml  # noqa: PLC0415

        # Build an in-memory config override
        config = {
            "symmetry": {"cage_radius": float(cage_radius)},
            "backbone": {
                "helix_length": int(helix_length),
                "num_helices": int(num_helices),
                "bundle_radius": float(bundle_radius),
            },
            "assembly": {
                "clash_cutoff": float(clash_cutoff),
                "min_interface_contacts": int(min_contacts),
                "min_interface_area": float(min_area),
            },
            "design": {"sequences_cpu": 3 if demo_mode else 8, "use_mock": demo_mode},
            "validation": {"rmsd_threshold": 2.5, "plddt_threshold": 70.0,
                           "api_retries": 3, "api_timeout": 60},
            "scoring": {"weights": {"bsa": 0.4, "shape_complementarity": 0.3,
                                    "hbonds": 0.2, "packing": 0.1}},
        }

        from protein_cage.pipeline.runner import PipelineRunner  # noqa: PLC0415

        with st.spinner("Running pipeline… this may take a minute."):
            try:
                runner = PipelineRunner(config=config, output_dir="outputs")
                summary = runner.run(
                    symmetry_type=symmetry_type,
                    demo=demo_mode,
                    skip_validation=skip_val,
                )
                st.session_state["summary"] = summary
                st.session_state["symmetry_type"] = symmetry_type
                if summary.get("status") == "success":
                    st.success("Pipeline completed successfully!")
                else:
                    st.error(f"Pipeline failed: {summary.get('reason')}")
            except Exception as exc:
                st.error(f"Pipeline error: {exc}")
                logger.exception("Pipeline error in Streamlit")
    else:
        st.info("Configure parameters in the sidebar and click **Run Pipeline**.")

    # Show summary if available
    if "summary" in st.session_state:
        summary = st.session_state["summary"]
        if summary.get("status") == "success":
            col1, col2, col3 = st.columns(3)
            col1.metric("Sequences designed", summary.get("num_sequences", 0))
            col2.metric("Passed validation", summary.get("num_passed_validation", 0))
            col3.metric("Symmetry", summary.get("symmetry_type", "–").title())

# ---- Tab 2: Structures ------------------------------------------------
with tab_structures:
    st.subheader("3D Structure Viewer")

    # Try to load from existing outputs
    sym = st.session_state.get("symmetry_type", "tetrahedral")
    assembly_path = Path("outputs") / sym / "assembled_cage.pdb"
    monomer_path = Path("outputs") / sym / "monomer_backbone.pdb"

    # Fall back to examples
    if not assembly_path.exists():
        assembly_path = Path("examples/tetrahedral_cage/assembled_cage.pdb")
    if not monomer_path.exists():
        monomer_path = Path("examples/tetrahedral_cage/monomer_backbone.pdb")

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("**Assembled Cage**")
        if assembly_path.exists():
            try:
                from stmol import showmol  # noqa: PLC0415
                from protein_cage.visualization.structure_viewer import StructureViewer  # noqa: PLC0415
                viewer = StructureViewer(width=500, height=400)
                view = viewer.view_assembly(assembly_path)
                showmol(view, height=400, width=500)
            except ImportError:
                st.warning("Install `stmol` and `py3Dmol` to enable 3D viewing.")
                with open(assembly_path) as f:
                    st.download_button("Download Cage PDB", f.read(), file_name="assembled_cage.pdb")
        else:
            st.info("Run the pipeline to generate structures.")

    with col_right:
        st.markdown("**Monomer Backbone**")
        if monomer_path.exists():
            try:
                from stmol import showmol  # noqa: PLC0415
                from protein_cage.visualization.structure_viewer import StructureViewer  # noqa: PLC0415
                viewer = StructureViewer(width=500, height=400)
                view = viewer.view_assembly(monomer_path, style="stick")
                showmol(view, height=400, width=500)
            except ImportError:
                with open(monomer_path) as f:
                    st.download_button("Download Monomer PDB", f.read(), file_name="monomer_backbone.pdb")
        else:
            st.info("Run the pipeline to generate structures.")

# ---- Tab 3: Sequences -------------------------------------------------
with tab_sequences:
    st.subheader("Designed Sequences")

    sym = st.session_state.get("symmetry_type", "tetrahedral")
    fasta_path = Path("outputs") / sym / "designed_sequences.fasta"
    if not fasta_path.exists():
        fasta_path = Path("examples/tetrahedral_cage/sequences.fasta")

    if fasta_path.exists():
        sequences = _parse_fasta_file(fasta_path)
        for seq_id, seq in sequences:
            with st.expander(seq_id):
                st.code(seq, language="text")
                st.button(f"Copy {seq_id}", key=f"copy_{seq_id}")
        with open(fasta_path) as f:
            st.download_button("Download All Sequences (FASTA)", f.read(), file_name="designed_sequences.fasta")
    else:
        st.info("Run the pipeline to generate sequences.")


def _parse_fasta_file(path: Path) -> list[tuple[str, str]]:
    """Parse a FASTA file into (id, sequence) pairs."""
    result = []
    current_id, current_seq = None, []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if current_id:
                    result.append((current_id, "".join(current_seq)))
                current_id = line[1:]
                current_seq = []
            else:
                current_seq.append(line)
    if current_id:
        result.append((current_id, "".join(current_seq)))
    return result


# ---- Tab 4: Scores & Rankings -----------------------------------------
with tab_scores:
    st.subheader("Interface Scores & Rankings")

    sym = st.session_state.get("symmetry_type", "tetrahedral")
    csv_path = Path("outputs") / sym / "rankings.csv"
    json_path = Path("outputs") / sym / "interface_scores.json"

    if not csv_path.exists():
        csv_path = Path("examples/tetrahedral_cage/interface_scores.json")
        json_path = csv_path

    if csv_path.exists() and csv_path.suffix == ".csv":
        df = pd.read_csv(csv_path)
        st.dataframe(
            df.style.background_gradient(subset=["composite_score"], cmap="YlGn"),
            use_container_width=True,
        )
        with open(csv_path) as f:
            st.download_button("Download Rankings CSV", f.read(), file_name="rankings.csv")

        # Bar chart of composite scores
        if "composite_score" in df.columns and "seq_id" in df.columns:
            st.bar_chart(df.set_index("seq_id")["composite_score"])

    elif json_path.exists():
        with open(json_path) as f:
            scores = json.load(f)
        if isinstance(scores, list):
            df = pd.DataFrame(scores)
            st.dataframe(df, use_container_width=True)
        else:
            st.json(scores)
    else:
        st.info("Run the pipeline to generate scores.")

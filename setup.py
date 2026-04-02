from setuptools import setup, find_packages

setup(
    name="proteincage",
    version="0.1.0",
    description="Modular pipeline for designing self-assembling protein nanocages from symmetry groups",
    author="karth-vader",
    url="https://github.com/karth-vader/ProteinCage",
    packages=find_packages(exclude=["tests", "notebooks", "apps", "vendor"]),
    python_requires=">=3.11",
    install_requires=[
        "numpy>=1.24",
        "scipy>=1.10",
        "biopython>=1.81",
        "torch>=2.0",
        "requests>=2.31",
        "pyyaml>=6.0",
        "pandas>=2.0",
        "click>=8.1",
    ],
    extras_require={
        "app": ["streamlit>=1.28", "py3Dmol>=2.0", "stmol>=0.0.9"],
        "dev": ["pytest>=7.4"],
    },
    entry_points={
        "console_scripts": [
            "proteincage=protein_cage.pipeline.runner:cli",
        ],
    },
)

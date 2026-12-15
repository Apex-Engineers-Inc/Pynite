# Select libraries that will be imported into Pynite for the user
from Pynite.FEModel3D import FEModel3D
from Pynite.ShearWall import ShearWall
from Pynite.Diagnostics import ModelDiagnostics, diagnose_instability, get_connectivity_summary, get_connectivity_graph
from Pynite.Analysis import AnalysisError, run_pre_analysis_checks
import Pynite

from importlib.metadata import version, PackageNotFoundError


__all__ = (
    "FEModel3D",
    "ShearWall",
    "ModelDiagnostics",
    "diagnose_instability",
    "get_connectivity_summary",
    "get_connectivity_graph",
    "AnalysisError",
    "run_pre_analysis_checks",
    "Pynite",
    "__version__",
)

try:
    __version__ = version("PyniteFEA")
except PackageNotFoundError:
    # Package not installed, use development version
    __version__ = "dev"

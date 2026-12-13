"""qbench: real optimisation problems, solved with QAOA on a from-scratch simulator and
with classical methods, compared on the same inputs."""
from .problems import DeliveryRoute, ExamTimetable, RiderSplit, make
from .qaoa import QAOA
from .qubo import QUBO

__version__ = "0.1.0"
__all__ = ["QUBO", "QAOA", "DeliveryRoute", "ExamTimetable", "RiderSplit", "make"]

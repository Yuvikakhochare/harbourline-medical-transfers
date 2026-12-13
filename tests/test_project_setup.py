import fastapi
import numpy
import pandas
import sklearn


def test_project_dependencies_are_available():
    assert fastapi.__version__
    assert numpy.__version__
    assert pandas.__version__
    assert sklearn.__version__

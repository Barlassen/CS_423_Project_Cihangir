import docloc_analysis
import docloc_hough
from docloc_core.api import Method, Sample  # noqa: F401


def test_packages_import():
    assert docloc_hough.__name__ == "docloc_hough"
    assert docloc_analysis.__name__ == "docloc_analysis"

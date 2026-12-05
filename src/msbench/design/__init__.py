"""Design analysis of the CALM-RIDE road studies.

``msbench design`` reproduces every planning number of the proposal from
``planning.toml``: power of the WP4.3 co-primary tests (``h3``), calibration
and power of gate G1 of WP2.3 (``g1``), precision of the H1 test (``h1``) and
the road load (``load``). ``simulate`` writes datasets in the plug-in folder
format, ``analysis`` holds the pre-registered analyses, and ``prereg`` the draft
pre-registrations. Needs the ``design`` extra (statsmodels, matplotlib).
"""

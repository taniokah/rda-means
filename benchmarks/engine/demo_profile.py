"""Bounded educational protocol. Not the research time-envelope search."""
DEMO_CASES = ("digits_k16", "csr_n4000_d512_k16_p01")
DEMO_SEED = 961501
DEMO_BUDGETS = (5., 50., 500., 1000., 2000.)
DEMO_CAPS = (1, 2, 5, 10, 20, 50, 100, 200)
DEMO_POLICY = "limited_demo_grid_v1"


def demo_search(probe, search_caps, fractional=False):
    report = search_caps(probe, DEMO_BUDGETS, fractional=fractional,
                         grid=DEMO_CAPS, refine=0)
    report.update(protocol=DEMO_POLICY, cap_grid=list(DEMO_CAPS),
                  refinement=0, research_envelope=False)
    # The historical safety-guard label means the finite demo grid ended,
    # not that a full research search was attempted.
    if report['termination'] == 'SAFETY_GUARD_REACHED':
        report['termination'] = 'DEMO_GRID_EXHAUSTED'
    return report

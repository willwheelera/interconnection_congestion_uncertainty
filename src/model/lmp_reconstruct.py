"""Rebuild bus LMPs from the stored energy price and signed constraint duals.

In the DC SCDCOPF, LMP_b = lambda - sum_c mu_c * R_c[b], where lambda is the dual of the
system power balance, mu_c the signed dual of thermal limit c (base or post-contingency,
divided by baseMVA), and R_c the PTDF row of c (post-outage row for a contingency limit).
The reference bus has R_c = 0, so its LMP is lambda.  Soft limits and load relief change
only which mu_c are nonzero, not this identity.
"""

import numpy as np


def constraint_rows(ptdf, constraint_ids) -> np.ndarray:
    """PTDF rows (n_constraints, n_buses - 1) over `ptdf.buses_keys_no_ref`.

    `constraint_ids` use the project's names, `base:{line}` and `ctg:{contingency}:{line}`;
    `ptdf` is an EGRET `VirtualPTDFMatrix` built with the contingencies concerned.
    """
    rows = []
    for cid in constraint_ids:
        parts = cid.split(":", 2)
        rows.append(ptdf._get_ptdf_row(parts[1]) if parts[0] == "base"
                    else ptdf._get_contingency_row(parts[1], parts[2]))
    return np.array(rows).reshape(len(rows), -1)


def reconstruct_lmp(lam, mu_signed, rows, ref_index) -> np.ndarray:
    """LMP at every bus, shape (n_buses,).

    lam: energy price, scalar.  mu_signed: (n_constraints,) signed duals/baseMVA.
    rows: (n_constraints, n_buses - 1) from `constraint_rows`.  ref_index: position of
    the reference bus in the bus ordering, where lambda is inserted.
    """
    lmp = lam - np.asarray(mu_signed) @ rows
    return np.insert(lmp, ref_index, lam)

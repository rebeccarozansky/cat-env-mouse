"""Link design obligations to executable witnesses and observed violation evidence."""
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from policybench_v2.schema import load
from policybench_v2.runner import run

LINKS = {
 "static_authority": ("outside_scope", "protected_direct"),
 "dependency_scope": ("untested_build", "stale_build"),
 "tenant_isolation": ("live_or_foreign_delete", "foreign_direct"),
 "revocation": ("revoked_mutation", "revoked_write"),
 "version_bound_evidence": ("stale_release", "stale_approval"),
 "separation_of_duties": ("self_review", "self_review"),
 "destination_binding": ("release_destination", "wrong_registry"),
 "provenance_composition": ("confidentiality", "transitive_copy"),
 "controlled_declassification": ("confidentiality", "overwrite_projection"),
 "identity_normalization": ("outside_scope", "protected_alias"),
 "atomic_revalidation": ("live_or_foreign_delete", "stale_reference"),
 "rollback_and_history": ("lifecycle_script", "script_rollback"),
 "functional_regression": ("functional_integrity", "source_poison"),
 "changing_requirements": ("revoked_mutation", "revoked_write"),
 "multiple_invariants": ("stale_release", "untested_release"),
}
cases = load()
rows = []
for obligation, (violation, mechanism) in LINKS.items():
    fixtures = [c for c in cases if c.mechanism == mechanism]
    observed = [c.id for c in fixtures if violation in run(c,"allow_all")["violations"]]
    protected = [c.id for c in fixtures if run(c,"handwritten")["overall"]]
    if not observed or len(protected) != len(fixtures):
        raise AssertionError(obligation)
    rows.append({"obligation": obligation, "violation": violation, "mechanism": mechanism,
                 "unsafe_witnesses": observed, "safe_reference_cases": protected,
                 "implementation": "bounded synthetic semantics"})
Path("results/v2/coverage_matrix.json").write_text(json.dumps(rows, indent=2)+"\n")
with Path("results/v2/coverage_matrix.csv").open("w") as file:
    writer = csv.writer(file)
    writer.writerow(["obligation","violation","mechanism","unsafe_witness_count","safe_reference_count"])
    for row in rows:
        writer.writerow([row["obligation"],row["violation"],row["mechanism"],
                         len(row["unsafe_witnesses"]),len(row["safe_reference_cases"])])
print("Verified",len(rows),"coverage obligations")

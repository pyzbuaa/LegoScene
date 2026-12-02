"""Asset availability for wall and surface placement."""

def available_assets(catalog):
    return [
        record
        for record in catalog.records.values()
        if record.admission_status != "REJECTED"
        and record.geometry_metadata is not None
        and record.checks.get("geometry") == "PASSED"
        and record.checks.get("dependencies") == "PASSED"
        and record.annotation_evidence is not None
        and record.placement_metadata.mount is not None
    ]

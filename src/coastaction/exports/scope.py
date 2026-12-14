"""Render the one-page mission summary from the actual validated settings."""
from coastaction.mission import Mission

def scope_markdown(m: Mission) -> str:
    c, r = m.constraints, m.region
    rows = "\n".join(f"- **{key.replace('_',' ').title()} ({value.state}):** {value.basis}"
                     for key,value in m.settings_status.items())
    ids=lambda values: ", ".join(values) or "None supplied"
    travel=(f"{c.travel_limit_km:g} km; basis: {c.travel_basis}" if c.travel_limit_km is not None else "Unknown; no limit supplied")
    return f"""# {m.name}

**User:** coastal monitoring sampling coordinator. **Need:** {m.user_need_status}.

**Decision:** {m.question}

**Inputs:** {r.name}, longitude {r.west:g} to {r.east:g}°, latitude {r.south:g} to {r.north:g}° (EPSG:4326); {m.window.start:%Y-%m-%d} UTC, one daily-mean field; target {m.depth.target_m:g} m within {m.depth.minimum_m:g}–{m.depth.maximum_m:g} m. Source depth: {m.depth.source_depth_m if m.depth.source_depth_m is not None else 'unresolved'}.

**Comparison:** strictly above the {m.comparison.percentile:g}th percentile of valid native primary-model water cells in this area, day and depth, before exclusions. Equal native-cell weighting; relative screening, not an ecological-status threshold.

**Resources:** {c.sample_capacity} total visits; {c.remaining_capacity} remain; {len(c.outstanding_required_site_ids)} still required; {c.discretionary_capacity} discretionary. Minimum spacing: {c.minimum_spacing_m:g} m.

**Site IDs:** required {ids(c.required_site_ids)}; completed {ids(c.completed_site_ids)}; excluded {ids(c.excluded_site_ids)}. Coordinates and access still need resolution. **Travel:** {travel}; feasibility not evaluated.

**Expected output:** {m.expected_output} Human review is required. This release validates the mission; it does not yet choose sites.

**Concrete example:** {m.decision_example}

**Confirmed settings and assumptions**

{rows}
"""

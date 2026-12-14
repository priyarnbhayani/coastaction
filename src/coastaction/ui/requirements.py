from datetime import datetime, timezone
import json
import streamlit as st
from pydantic import ValidationError
from coastaction.requirements import EvidenceRecord, save_evidence, load_evidence

def render_evidence(root):
    st.subheader("Test the benefit with a practitioner")
    benefit=json.loads((root/"project_notes/benefit_test.json").read_text())
    st.write(benefit["primary_benefit"])
    with st.expander("Comparison and measurements"):
        st.write(benefit["comparison"])
        st.write("**Measure:** "+benefit["primary_metric"])
        for item in benefit["quality_guardrails"]: st.write("• "+item)
        st.caption(benefit["proposed_design"])
        st.info("Proposed test only. No benefit measurements or practitioner validation are recorded in the shipped project.")
    notes=json.loads((root/"project_notes/practitioner_notes.json").read_text())
    with st.expander("Questions for the practitioner"):
        for question in notes["questions"]: st.write("• "+question)
    with st.expander("Record actual feedback or an organiser clarification"):
        st.caption("Capture received evidence and its effect on the project. This saves a local record; it sends no message and does not automatically resolve the checklist.")
        with st.form("evidence_form",clear_on_submit=False):
            kind=st.selectbox("Evidence type",["practitioner_feedback","organiser_clarification"],key="evidence_kind")
            topic=st.text_input("Topic or practitioner role",key="evidence_topic",max_chars=200)
            source=st.text_input("Source reference and context",key="evidence_source",max_chars=1000,
                                 help="For example, a dated mentor conversation or an organiser announcement. Avoid private invitation links or credentials.")
            observed=st.date_input("Date received (UTC)",value=datetime.now(timezone.utc).date(),max_value=datetime.now(timezone.utc).date(),key="evidence_date")
            summary=st.text_area("Actual feedback or clarification",key="evidence_summary",max_chars=6000,
                                 help="For practitioner feedback, record current site selection, constraints to preserve and unusable locations.")
            change=st.text_area("Resulting project change or follow-up",key="evidence_change",max_chars=3000)
            state=st.selectbox("Evidence review",["needs_review","accepted","rejected"],key="evidence_review")
            basis=st.text_area("Reason for accepting or rejecting",key="evidence_review_basis",max_chars=2000)
            actual=st.checkbox("This records evidence actually received",key="evidence_actual")
            submit=st.form_submit_button("Save evidence record",key="save_evidence")
        if submit:
            try:
                record=EvidenceRecord(kind=kind,topic=topic,source_reference=source,observed_on=observed,
                    summary=summary,project_change=change,review_state=state,review_basis=basis,actual_feedback_attested=actual)
                save_evidence(root,record)
                st.success("Evidence record saved for review.")
            except ValidationError as exc:
                for error in exc.errors(include_url=False,include_input=False):
                    st.error(f"{' / '.join(map(str,error['loc']))}: {error['msg']}")
            except OSError:
                st.error("The evidence record could not be saved. Check folder permissions.")
    records, skipped=load_evidence(root)
    st.caption(f"{len(records)} received-evidence records saved locally. User need remains unvalidated until the feedback and proposed changes are reviewed.")
    if skipped: st.warning(f"{skipped} evidence file(s) could not be read; check the files under runs.")
    for path,record in records:
        with st.expander(f"{record.observed_on} · {record.topic} · {record.review_state}"):
            st.write(record.summary)
            st.write("**Change or follow-up:** "+record.project_change)
            st.caption("Source: "+record.source_reference)
            if record.review_basis: st.write("**Review basis:** "+record.review_basis)
            st.download_button("Download evidence JSON",data=record.model_dump_json(indent=2),
                               file_name="coastaction_evidence.json",mime="application/json",key="download_"+path.parent.name)

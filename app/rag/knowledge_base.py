"""The retrieval corpus.

Deliberately small and hand-curated: every entry is generic triage guidance
with no patient data and no dosing information. Adding a document here and
re-running `python -m scripts.build_embeddings` is the whole ingestion
pipeline.
"""

MEDICAL_KNOWLEDGE = [
    {
        "id": "cardiology_acs",
        "specialty": "Cardiology",
        "text": """
Chest pain or pressure accompanied by shortness of breath, diaphoresis,
nausea, or pain radiating to the arm, shoulder, neck or jaw is a recognised
pattern for possible acute coronary syndrome and warrants urgent
cardiovascular assessment. Standard early evaluation includes a 12-lead ECG
within 10 minutes of presentation, serial cardiac troponin measurement, and
continuous cardiac monitoring. Risk is elevated in patients with diabetes,
hypertension, smoking history, or known coronary artery disease. Presentation
may be atypical in women, older adults, and patients with diabetes.
""",
    },
    {
        "id": "cardiology_heart_failure",
        "specialty": "Cardiology",
        "text": """
Progressive exertional breathlessness with orthopnoea, paroxysmal nocturnal
dyspnoea, or bilateral ankle swelling suggests possible heart failure and
warrants cardiology assessment. Useful initial investigations include BNP or
NT-proBNP, echocardiography, chest radiography, and assessment of fluid
status. Sudden weight gain over days is a relevant marker of decompensation.
""",
    },
    {
        "id": "neurology_stroke",
        "specialty": "Neurology",
        "text": """
Sudden onset of facial asymmetry, unilateral limb weakness, speech
disturbance, visual loss, or acute severe headache is a time-critical
neurological presentation. Stroke pathways are time-dependent, so the time
the patient was last known well must be established immediately and urgent
neuroimaging arranged. Any sudden focal neurological deficit should be
treated as emergent until assessed.
""",
    },
    {
        "id": "neurology_headache",
        "specialty": "Neurology",
        "text": """
Headache features that warrant escalation rather than routine review include
sudden maximal onset within seconds, headache with fever and neck stiffness,
headache with new focal neurology, headache worsened by lying flat or by
Valsalva, and new headache in a patient over 50. Chronic recurrent headache
without these features is generally suitable for routine assessment.
""",
    },
    {
        "id": "respiratory_asthma_copd",
        "specialty": "Pulmonology",
        "text": """
Wheeze, cough, and breathlessness that vary over time or with triggers
suggest an obstructive airways process and warrant respiratory assessment
including peak flow or spirometry. Markers of severity include inability to
complete sentences, respiratory rate above 25, oxygen saturation below 92
percent on room air, and use of accessory muscles. Severe features require
emergency assessment rather than outpatient referral.
""",
    },
    {
        "id": "respiratory_pe",
        "specialty": "Pulmonology",
        "text": """
Sudden pleuritic chest pain with breathlessness, particularly after
immobility, recent surgery, long travel, pregnancy, or with unilateral calf
swelling, raises the possibility of pulmonary embolism. Assessment typically
involves a validated clinical probability score, D-dimer where probability is
low, and CT pulmonary angiography where probability is high. This is an
emergent pathway, not a routine one.
""",
    },
    {
        "id": "respiratory_infection",
        "specialty": "Pulmonology",
        "text": """
Productive cough with fever, focal chest signs, and breathlessness suggests
lower respiratory tract infection. Severity assessment considers confusion,
respiratory rate, blood pressure, age, and oxygen saturation. Patients with
low severity scores and no hypoxia are commonly managed in the community with
safety-netting advice and planned follow-up.
""",
    },
    {
        "id": "emergency_red_flags",
        "specialty": "Emergency Medicine",
        "text": """
Findings that override specialty routing and require immediate emergency
assessment include chest pain with haemodynamic instability, oxygen
saturation below 92 percent, altered consciousness or new confusion, signs of
sepsis such as fever with tachycardia and hypotension, sudden focal
neurological deficit, severe uncontrolled bleeding, and anaphylaxis. In these
presentations the correct action is escalation, not scheduling.
""",
    },
    {
        "id": "emergency_sepsis",
        "specialty": "Emergency Medicine",
        "text": """
Suspected infection combined with any of: new confusion, respiratory rate at
or above 22, or systolic blood pressure at or below 100 mmHg, should be
escalated for immediate senior clinical review. Sepsis pathways are
time-critical and delay in recognition is a recognised cause of avoidable
harm.
""",
    },
    {
        "id": "general_practice_routing",
        "specialty": "General Practice",
        "text": """
Presentations without red flags, without severity markers, and without a
clear single-organ specialist indicator are appropriately routed to general
clinical assessment. Typical examples include stable chronic symptoms,
generalised fatigue without alarm features, mild self-limiting illness, and
routine medication or preventive care review. Routine routing should always
be paired with explicit safety-netting advice.
""",
    },
    {
        "id": "general_practice_safety_netting",
        "specialty": "General Practice",
        "text": """
Safety-netting means telling the patient which specific new or worsening
symptoms should prompt them to seek urgent care, how quickly to act, and
where to go. Every non-emergent care plan should include safety-netting
appropriate to the differential considered, along with a defined review
interval and the conditions under which the plan should be reconsidered.
""",
    },
    {
        "id": "documentation_standards",
        "specialty": "General Practice",
        "text": """
A care plan supporting clinical decisions should state what is to be done
next, what assessments are recommended and why, what is to be monitored and
over what interval, whether physician review is required, and what would
change the plan. Recommendations should be actionable and specific rather
than generic, and should acknowledge information that is missing from the
intake record.
""",
    },
]

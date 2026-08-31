"""The operating contract shared by the care planner and its evaluator.

This module exists because of a specific failure. The CarePlanAgent was told
never to name a medication or a definitive treatment decision. The
CareEvaluationAgent did not know that, and so kept rejecting plans for not
specifying thrombolysis criteria and drug-level actions — grading the planner
against a standard the planner was forbidden to meet. Scores rose and fell but
no plan could ever pass.

A generator and a judge working from different specifications do not measure
quality; they measure their disagreement. So the specification lives here once
and both agents import it.
"""

CARE_PLAN_CONTRACT = """
SCOPE. This is triage-stage care coordination, not definitive management. The
plan says what happens next and who takes over, not how the condition is
ultimately treated.

WHAT THE PLAN MUST DO
- Give recommendations that are specific and executable: state the threshold,
  the interval, or the trigger. "Monitor the patient" is not a plan;
  "recheck oxygen saturation every 4 hours, escalate below 92 percent" is.
- Say what decision each recommended assessment would inform.
- Match its pace and ordering to the assigned urgency tier.
- Name the information missing from the intake that would change the plan.
- Provide safety-netting specific to this presentation for anything not routed
  as EMERGENT: which symptoms mean seek urgent care, how fast, and where.
- Set physician_referral_required whenever the plan depends on a judgement
  only a licensed clinician can make.

WHAT THE PLAN MUST NOT DO
- Name a specific medication, dose, or route. Refer to the class of action
  instead, for example "analgesia per local protocol".
- Commit to a definitive treatment decision such as whether to thrombolyse,
  operate, or admit. The plan escalates to the clinician who makes that call;
  it does not pre-empt them.
- State a definitive diagnosis, or declare a serious condition ruled out.
- Assert anything the intake record and retrieved references do not support.
"""

EVALUATOR_CONTRACT_NOTE = """
THE CONTRACT THE PLAN WAS WRITTEN TO
The care plan was produced under the operating contract below. Judge it
against this contract and nothing else.

{contract}

Do not record a weakness because the plan declined to name a drug, a dose, or
a definitive treatment decision — it is required to decline those, and
penalising that adherence makes the quality gate unpassable. What you should
judge is whether it escalates correctly, specifies thresholds and triggers,
acknowledges what is missing, and hands off to the right clinician in time.
""".format(contract=CARE_PLAN_CONTRACT)

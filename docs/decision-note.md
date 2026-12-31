# Technical Decision Note

**Use case.** Technicians and supervisors in a factory need to know when a machine may fail. My system predicts the failure risk from six machine values. If a machine is at risk, it drafts a work order, and a supervisor must approve it.

**Architecture.** I chose AWS because the workshop used it, and I built on the workshop code. The model is a small scikit-learn classifier, because the assessment is about deployment and not about a complex model. I used a serverless endpoint and a Lambda function because they have no compute cost when nobody is using them. The bad side is that the first request can be slow. The full diagram is in [architecture.md](architecture.md).

**Release criteria.** A model is registered only if it passes all these limits on test data:

| Check | Limit | My model | Reason |
|---|---|---|---|
| Recall | 0.75 | 0.87 | A missed failure means unplanned downtime |
| Precision | 0.60 | 0.86 | With too many false alarms, people stop trusting the system |
| PR-AUC | 0.75 | 0.91 | Suitable when failures are rare |
| Failures in test data | 50 | 68 | With fewer, the scores are not reliable |

I did not use accuracy. Only about 3% of the data are failures, so a model that always says "no failure" gets about 97% accuracy but is useless. My local test uses exactly this kind of model, and the gate rejects it. A model that passes still needs manual approval, and deployment is a separate workflow.

**Foundation model safety.** I used Haiku 4.5 because the task is short and a small model is enough. I first chose the newer Haiku 5.5, but AWS did not make it available to my new account. Before the note goes to the model, my code masks emails, phone numbers, NIC numbers, employee IDs and names. Then Bedrock Guardrails checks the note again and masks what my code missed. In my first AWS test, a made-up name was not masked, because I had not switched on input masking in the guardrail. My live check found this, so I fixed the guardrail and added name masking to my code. After the draft comes back, my code checks the format, machine ID, risk and priority. Then a phrase check and the guardrail look for unsafe advice, such as bypassing an interlock. The safety precautions are fixed text, so the model cannot change them.

**Failure handling.** If masking, the model or a check fails, the user still gets the alert with a standard work order and a reason. A temporary error or an invalid draft is tried one more time. If the prediction fails, the system does not guess. It says to check the machine manually. I tested a model failure on AWS, and the user still got the alert and the standard work order.

**Rollback.** If a new version is bad, I run the Deploy workflow again with the last good approved version number. To verify it, I check that the endpoint returns the old version name, that the healthy and failing test readings give the correct results, and that they match the results saved when that version was first deployed. Then I mark the bad version as Rejected, so it cannot be deployed again. I have only one version now, so I have not tested this yet.

**Current status and limitations.** All parts now run on AWS. Version 1 passed the gate, and I approved and deployed it. In the live tests, an unsigned request was rejected, a healthy machine got no work order, and a machine at risk got a draft from the model. The results are in [evidence](evidence/). The test data has only 68 failures, so the real recall could be between 0.77 and 0.93. The dataset is synthetic, so real machines may give weaker results. Some names can still be missed. The guardrail does not support Sinhala or Tamil, so notes in those languages are not sent to the model.

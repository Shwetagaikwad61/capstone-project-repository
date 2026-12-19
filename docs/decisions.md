# Decision records

## 1. Reuse the trained pipelines in the API

- **Context.** The offline scripts and API both need the same feature transformations.
- **Decision.** Load the saved ETA and cancellation pipelines at startup and let them prepare incoming orders.
- **Consequence.** Both prediction endpoints matched the offline results on five held-out orders.

## 2. Set the cancellation cutoff by business cost

- **Context.** The capstone assigns INR 120 to a missed cancellation and INR 15 to a false flag.
- **Decision.** Select the 0.63 cutoff using out-of-fold training predictions.
- **Consequence.** At that cutoff, test costs were INR 6,045.15 per 1,000 orders versus INR 6,346.15 at 0.50. The system catches 45.86% of cancellations, and only 20.22% of flags are correct.

## 3. Keep identifiers out of prediction logs

- **Context.** Operators need to monitor errors, latency, and flag rates.
- **Decision.** Record the time, endpoint, model version, prediction, confidence, latency, and status. Omit identifiers and request bodies.
- **Consequence.** The 200-request run verified the approved log fields. The logs support aggregate monitoring without tracking individual customers.

## 4. Use reranked policy retrieval and a similarity cutoff

- **Context.** The support assistant should answer from the help centre and handle unrelated questions.
- **Decision.** Use reranked results for policy selection and require a top dense similarity of at least 0.30 before attempting a policy answer.
- **Consequence.** In the golden-set evaluation, the assistant returned 9 expected policies, 2 wrong policies, and 5 refusals. The source ID helps reviewers trace which policy was used.

## Risk register

| Risk | Evidence | Response |
| --- | --- | --- |
| Unreliable ETA when distance is missing | RMSE was 14.27 minutes on the missing-distance subset. | Verify distance before displaying an ETA and communicate uncertainty on longer routes. |
| Uneven cancellation flagging by city | The lowest-to-highest selection ratio was 0.710. | Review city-level errors with more labelled orders and compare intervention costs. |
| Missed prompt injections | The combined guard detected 9 of 10 attempts: 90% recall and 100% precision on the 20-message development test set. One attack remained undetected. | Keep the limitation visible and test on new attack and benign messages before customer use. |
| Wrong help-centre policy | Two golden questions received the wrong policy. | Return the source ID and review wrong-policy cases before expanding use. |
| Delivery distribution shift | The simulated shift produced significant distance and weather drift. | Investigate PSI above 0.20 and check performance once labelled outcomes are available. |

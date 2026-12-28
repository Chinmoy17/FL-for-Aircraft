1. TMLR scope and what it looks for
The Transactions on Machine Learning Research (TMLR) is a strong potential venue for this work. Its scope is broader than papers proposing entirely new learning algorithms. It explicitly welcomes:
- New algorithms supported by sound empirical validation.
- Experimental studies that reveal new insights into how learning systems behave.
- Applications of existing ML methods that expose their strengths and weaknesses.
- New learning tasks and evaluation methodologies.
- Reproducibility studies and new analysis or visualization methods.
Its central acceptance questions are whether the claims are supported by convincing evidence and whether some part of the ML research community would be interested in the findings. Technical correctness matters more than subjective significance. 
jmlr.org+1


That distinction matters for your paper: you do not necessarily need to invent a new federated-learning algorithm to make it suitable for TMLR. A rigorous empirical study that reveals a previously underexplored interaction between client heterogeneity, personalization and adversarial robustness can be a valid contribution.

There are two important practical details:
- TMLR uses rolling submissions and double-blind, open reviewing. Its FAQ says the review process aims for a decision around nine weeks, but this is not guaranteed; papers exceeding 12 main-body pages can take longer. 
  jmlr.csail.mit.edu+1
- Your arXiv preprint is not itself a problem. TMLR permits overlap with preprints, but does not permit reuse of text, figures or results from published, accepted or concurrently submitted archival work. 
  jmlr.org
2. How good a fit is your aircraft-prognostics paper?
Good scope fit
My assessment is that this is a credible TMLR submission candidate, but it needs a substantial scientific and narrative revision before submission.

I read the current 35-page arXiv version, including its experimental design, results, discussion and limitations. The paper is:

Robust and Personalized Federated Learning for Aircraft-Engine Prognostics under Benign and Adversarial Client Heterogeneity.

The central idea is that federated aircraft-engine prognostics has two distinct problems:
1. Benign heterogeneity: honest fleet operators have structurally different fault distributions.
2. Adversarial heterogeneity: a compromised participant submits malicious model updates.
You investigate both using a multi-task 1D CNN on C-MAPSS, with personalization methods for the first problem and Byzantine-robust aggregation for the second. 
arXiv+1


This is a good match for TMLR's interest in experimental work that reveals how learning methods behave under different conditions. In particular, the paper does not just report that one algorithm has a lower RMSE. It investigates why different remedies work, where they fail, and how two classes of remedies interact.
Where the contribution is strongest
Contribution	Current evidence	TMLR relevance
Structural non-IID prognostics	FedRep closes approximately 70% of the local-to-centralized RMSE gap	Strong empirical insight into personalization
Comparative FL evaluation	FedProx, FedRep, FedCCFA and reweighting	Useful controlled comparison
Failure-masking backdoor	94.9% ASR against FedAvg while clean metrics remain similar	Interesting safety and robustness finding
Robust aggregation	Krum reduces backdoor ASR to approximately 6.4% in the primary experiment	Important result, with limitations
Joint defense	FedRep + Krum achieves approximately 2.8% honest-mean ASR	Strong cross-axis contribution
Generalization	Additional six-client and harder-dataset experiments	Helps establish that results are not isolated to one setup
These results are already present in the paper. 
arXiv+2


The most interesting scientific finding, in my opinion, is not the 70% improvement or the 94.9% ASR individually.

It is this:

Personalization helps honest clients learn from structurally different data, but personalization does not automatically protect the shared representation from malicious updates.

That is a much more interesting learning-systems observation than simply comparing FedAvg, FedProx and Krum.
Where I see the biggest risks
I would address these before worrying about stylistic improvements.
1. Test-set model selection
Critical

Your paper says the best round of each FL run is selected by the lowest NASA score on the pooled test set. Applying the same selection rule to all methods does not remove test-set leakage. The reported test performance is being used to select the checkpoint.

I would introduce a separate validation set for checkpoint selection and reserve the test set for final evaluation. This may change some reported results, so the experiments need to be rerun.
2. Krum's formal assumptions
Critical

The primary federation has four clients and uses Krum with \(f=1\). The paper itself acknowledges that the coordinated two-attacker experiment falls outside Krum's formal resilience guarantee. The six-client experiment also shows that results depend on federation size.

Do not narrate this as Krum formally tolerating two malicious clients. Present it as an empirical observation in a deliberately difficult setting, and separate it from the formal guarantee.
3. Physical realism of the backdoor
Major

The trigger is a fixed \(-3.5\sigma\) perturbation to the T30 sensor channel. Your manuscript explicitly acknowledges that this has not been validated against real turbofan telemetry.

Keep the failure-masking result, but call it a controlled, sensor-informed simulated backdoor. Do not imply that the trigger is a validated physical failure signature.
4. Statistical strength
Major

Five seeds are useful for an initial controlled study, but the Krum results include substantial seed-to-seed variation. For example, some untargeted-attack results have a bimodal distribution.

Increase the number of seeds where feasible, show individual runs, and use uncertainty estimates that respect the grouping of engines and clients.
5. Scope of generalization
Major

C-MAPSS is a simulated benchmark, not a collection of operational airline telemetry. Your findings demonstrate behaviour on a controlled prognostics benchmark, not verified safety in an operational fleet.

Make this distinction central to the limitations and discussion.

The first issue is particularly important. I would not submit the current experimental results unchanged until the test-set checkpoint-selection protocol has been corrected. 
arXiv+2

3. How I would rewrite the paper
I would not simply polish the existing 35-page manuscript. I would restructure it around one central research question:
How do structural client heterogeneity and Byzantine poisoning interact in federated prognostics, and can personalization and robust aggregation jointly address these challenges?

This is a much stronger TMLR narrative because it makes the paper an investigation of the behaviour and interaction of learning methods.
A. Change the title
The existing title is descriptive but rather long. I would consider:
My preferred title
When Personalization Meets Byzantine Robustness: Federated Learning for Aircraft-Engine Prognostics
This puts the interaction between the two research problems at the centre of the paper.

Alternative 1

Federated Aircraft-Engine Prognostics under Structural Heterogeneity and Adversarial Client Updates

More technical and conservative.

Alternative 2

Understanding Personalization and Robust Aggregation in Federated Prognostics

More aligned with TMLR's emphasis on understanding learning behaviour.

I prefer the first title because the interaction between personalization and robustness is your most interesting contribution.
B. Rewrite the abstract around one argument
Your current abstract is good at communicating the experimental results, but it reads like a summary of two separate studies.

I would make the abstract progress through four stages:
1. The problem: federated prognostics faces both structurally different honest clients and potentially malicious participants.
2. The research question: do methods that address one problem also address the other?
3. The experimental design: controlled C-MAPSS federation, personalization methods, attack/aggregation comparisons and joint evaluation.
4. The findings: personalization improves benign heterogeneous learning, robust aggregation reduces targeted poisoning, and combining them gives better joint behaviour.
A possible revised draft, subject to rerunning the experiments, is:
Federated learning offers a way for aircraft-engine operators to collaboratively develop remaining-useful-life (RUL) models without exchanging raw sensor telemetry. However, a federation of independent operators faces two distinct challenges: honest clients may observe structurally different degradation and fault distributions, while compromised clients may submit updates intended to manipulate the global model. Although personalization and Byzantine-robust aggregation address these problems separately, their interaction in safety-oriented prognostics remains insufficiently understood.

We investigate this interaction through a controlled empirical study on NASA's C-MAPSS turbofan benchmark using a multi-task temporal convolutional model for RUL estimation and fault classification. We first compare server-side reweighting, proximal regularization, representation personalization and clustered federated learning under fault-mode-based client heterogeneity. We then evaluate multiple poisoning strategies and robust aggregation methods, including a targeted sensor-value backdoor designed to mask fault classification while preserving clean-set predictive performance. Finally, we evaluate whether combining personalization with robust aggregation improves performance under simultaneous benign and adversarial heterogeneity.

Our experiments show that representation personalization substantially narrows the performance gap between local-only and centralized training under structural heterogeneity. However, personalization alone does not provide reliable protection against targeted poisoning of the shared representation. Robust aggregation reduces the effectiveness of the evaluated backdoor, and combining representation personalization with robust aggregation improves the joint predictive and security outcomes in our controlled experiments. These findings demonstrate that predictive performance, personalization and adversarial robustness should be evaluated jointly when studying federated prognostic systems. We discuss the limitations of the simulated sensor trigger, small federation sizes and benchmark-based evaluation, and identify the additional evidence needed before transferring these findings to operational fleets.




Important: This is a narrative draft, not a claim that the current numerical results are ready for publication. Insert the exact results only after the evaluation protocol is corrected.
4. New paper structure
I would target a concise main paper, with extensive experimental configurations and supplementary analyses in the appendix.

TMLR does not impose a simple universal hard page limit. Its FAQ specifically notes that papers exceeding 12 main-body pages can take longer to review. I would aim for approximately 12–15 pages of main content, excluding supplementary material where appropriate. 
jmlr.csail.mit.edu

Section	Proposed content	Approx. pages
1. Introduction	Research question, motivation, contributions	1.5
2. Background and related work	FL prognostics, personalization, Byzantine robustness	1.5
3. Problem formulation	Federation, heterogeneity, threat model	1
4. Experimental methodology	C-MAPSS, model, partitions, algorithms, metrics	2
5. Benign heterogeneity	Personalization and optimization results	1.5
6. Adversarial heterogeneity	Attack and aggregation results	2
7. Joint evaluation	FedRep + Krum and interaction analysis	1.5
8. Discussion and limitations	Interpretation, deployment implications, limitations	1
9. Conclusion	Main findings	0.5
What to change in the narrative
Introduction: Start with the learning problem, not the general importance of aircraft safety. Explain why independent operators create structural distribution differences, and why a federation introduces a second problem: clients may not all be honest.

Related work: Organize it by the research questions rather than by a long catalogue of algorithms:
- FL for prognostics.
- Personalization under heterogeneous clients.
- Byzantine robustness and backdoor evaluation.
- The intersection of personalization and robustness.
Reduce repeated claims about how few papers study both areas. Make the gap precise and support it with a carefully verified literature comparison.

Methodology: Clearly distinguish the model architecture, data partition, learning algorithm, attacker assumptions and aggregation rules. A reader should be able to reproduce the experiment without searching across multiple sections.

Results: Avoid narrating every table row. Each subsection should answer a specific question, then present the evidence, uncertainty and interpretation.

Discussion: This should be one of the strongest sections. Explain why personalization helps one type of heterogeneity but fails to solve the other. Then explain why the combined approach works in the evaluated setting and where its guarantees end.
5. Figures: I would redesign them substantially
Your existing figures contain a lot of technical detail. I would make the main paper more analytical, with fewer but more informative figures.

Here is the figure plan I would use.


Figure 1 — Unified research framework

Show the two axes of the study: honest structural heterogeneity and adversarial client behaviour. Show where personalization and robust aggregation operate.

Purpose: Establish the whole research question immediately.




Figure 2 — Dataset and client partition

Show FD001 and FD003, their fault-mode differences, the four-client split and the train/validation/test partition.

Purpose: Make the source of structural non-IID heterogeneity understandable.




Figure 3 — Multi-task personalized architecture

Illustrate the shared encoder, local RUL head and local fault-classification head. Mark which parameters are transmitted and aggregated.

Purpose: Explain the FedRep adaptation without making readers reconstruct it from prose.




Figure 4 — Benign heterogeneity results

Compare local-only, centralized, FedAvg, FedProx, FedRep and FedCCFA. Show per-client results and uncertainty, not just pooled means.

Purpose: Make the personalization finding visually obvious.




Figure 5 — Attack × aggregator matrix

Use a heatmap for RMSE and a separate heatmap for attack success rate. Show the individual seed results in supplementary material.

Purpose: Replace a collection of repetitive bar plots with a compact comparison.




Figure 6 — Clean versus triggered evaluation

Compare clean and triggered fault-classification metrics, with RUL metrics presented separately.

Purpose: Demonstrate why clean-set predictive performance alone is insufficient.




Figure 7 — The interaction experiment

Compare FedAvg, FedRep, Krum and FedRep + Krum across clean predictive performance, ASR and uncertainty.

Purpose: Make the paper's central finding the visual climax.



These are visual design references, not replacements for your actual experimental figures.
Figures I would move to the appendix
- Detailed architecture and training-flow diagrams.
- Full five-attack definitions.
- Full aggregation hyperparameter comparisons.
- Per-seed plots for every experiment.
- Complete FD002+FD004 results.
- Additional client-count experiments.
- Sensitivity analysis of trigger strength and poisoning fraction.
The key is that the main paper should tell one story, not display every experiment you have ever run.
6. Experiments I would add before TMLR
This is where I would spend most of the revision effort.
Experiment	What it resolves	Priority
Validation-based checkpoint selection	Removes test-set selection bias	Essential
10–20 random seeds where feasible	Improves uncertainty estimates	High
Trigger-strength sensitivity	Tests dependence on the fixed \(-3.5\sigma\) trigger	High
Poisoning-fraction sensitivity	Tests dependence on the 30% poisoning setting	High
Alternative sensor channels	Tests whether the finding is sensor-specific	High
More client partitions	Tests robustness to the chosen partition	High
Larger federation	Tests aggregation behaviour beyond four clients	High
Adaptive-attack evaluation	Tests the limits of Krum against defense-aware poisoning	High
Per-client predictive metrics	Clarifies personalization benefits	Medium
Communication and computation costs	Adds deployment-relevant comparison	Medium
One additional point: I would separate two questions in the evaluation.
- Does the method improve RUL estimation?
- Does it prevent the targeted failure-masking behaviour in the fault-classification head?
A low RUL RMSE does not prove that the fault-classification output is trustworthy. Your paper already makes this observation; the revised figures and experimental design should make the distinction impossible to miss.
The Krum experiment needs particular care
I would explicitly divide the results into:
1. Formal single-Byzantine setting: evaluate Krum within its stated resilience assumptions.
2. Coordinated two-attacker stress test: report the observed behaviour without claiming a formal guarantee.
3. Larger federation: compare the correctly parameterized Krum configurations where the assumptions permit them.
This would make your paper more rigorous, not less impressive. A careful empirical boundary is a better TMLR contribution than an overgeneralized robustness claim.
7. What should the final contribution claims be?
I would reduce the current four contributions into three.
Revised contribution	Claim
C1. Heterogeneity analysis	A controlled comparison of personalization and optimization strategies for fault-mode-based non-IID prognostics
C2. Adversarial analysis	An evaluation of how poisoning and robust aggregation affect multi-task federated prognostics, including clean-versus-triggered performance
C3. Interaction analysis	An empirical investigation of why personalization and robust aggregation must be considered jointly
I would avoid claiming that:
- FedRep is universally superior for federated prognostics.
- Krum is generally resistant to coordinated attackers.
- The simulated trigger represents a verified physical attack on real aircraft engines.
- The combined method guarantees safety in deployed fleets.
Those are not necessary to make the paper valuable.
8. TMLR submission considerations
A few policy points are particularly relevant to your publication history.
- arXiv: Your existing preprint is acceptable. TMLR explicitly permits preprint overlap. 
  jmlr.csail.mit.edu
- Applied Soft Computing: Since you previously submitted the work there and received a rejection, make sure that submission is fully closed before submitting to TMLR. A rejected submission is not a simultaneous submission.
- Text and figures: Rewrite the manuscript and create new figures as part of the revision. TMLR does not permit reuse of text, figures or results from previously published, accepted or concurrently submitted archival papers. The existing arXiv preprint is explicitly treated differently. 
  jmlr.org
- Review: TMLR has one discussion phase, lasting at least two and up to four weeks, during which authors and reviewers can exchange comments and revised manuscripts. 
  jmlr.csail.mit.edu
- Research vision: Starting January 2027, TMLR has announced that authors will be asked to explain how a submission fits into their broader research vision. Prepare a concise, genuine explanation of how this work contributes to trustworthy collaborative learning and safety-critical ML. 
  TMLR Blog
Official pages: Editorial policies · FAQ · 2027 editorial changes.
9. My final assessment
TMLR suitability: good
The paper has a meaningful empirical contribution, a clear application domain, multiple controlled comparisons and an interesting interaction between personalization and adversarial robustness.

What already works
- A coherent two-axis research problem.
- Useful empirical results rather than a purely application-driven paper.
- A particularly interesting clean-performance-versus-backdoor finding.
- A joint defense experiment that ties the two research axes together.
What could prevent acceptance
- Test-set checkpoint selection.
- Limited evidence for the physical realism and generality of the trigger.
- Small client counts and five-seed experiments.
- Claims that could be interpreted as stronger than the formal robustness guarantees.

My recommendation: submit to TMLR after a scientific revision, not merely a language and formatting revision. The test-set selection protocol is the first thing to fix; the sensitivity and generalization experiments are the next major investments.

I would preserve the core research direction and the main finding. I would not spend time inventing a new FL algorithm simply to make the paper appear more novel. TMLR explicitly accepts rigorous empirical studies of existing methods when they reveal useful insights into learning behaviour.
10. A practical next step
I suggest treating this as a code-and-paper revision project with three deliverables:
1. Experimental audit: identify every experiment affected by test-set checkpoint selection, rerun it with validation-based selection, and produce a new results ledger.
2. Figure redesign: generate the seven main-paper figures above from the corrected experiment outputs.
3. Manuscript rewrite: restructure the paper around the interaction of personalization and Byzantine robustness, moving detailed configurations and secondary results into the appendix.
I can also turn this into a detailed coding-agent prompt that tells your agent how to audit the experiment scripts, modify the evaluation protocol, regenerate the plots and rewrite the manuscript without inventing results.
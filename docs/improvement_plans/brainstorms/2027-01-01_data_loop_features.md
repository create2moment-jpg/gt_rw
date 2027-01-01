# Brainstorm 2027-01-01: features around the data loop

**Question of the owner:** "Regarding your analysis, is there any features that we can integrate that could be useful. Can we do a brainstorming session"
**With:** owner (answers open), Opus 5.6. Background: [DQ-1](../topics/designs/DQ-1_split_quality_module.md)

**Thread:** we have many lists of suspicions and nothing that records which of them were right. Without that, no limit, filter or relabelling can be justified.

## Ideas
| # | Idea | Step it makes better | Now / later / no | Reason |
|---|---|---|---|---|
| 1 | **Review queue:** open a suspicion in the player, one key for *label wrong / label right / unsure*, next case. Result: how often each rule is right, and a list for the label team | deciding whether a rule may be used at all | **now (recommended)** | works for every list we have or will build; 30 cases per rule are enough for a first impression |
| 2 | **Probably missing labels:** objects that several models see over several frames and nobody labelled, ranked over all sequences | finding the error no rule can see | next, feeds 1 | needs two or more nights; models trained on the same labels can share the same mistake |
| 3 | **Compare two dataset versions:** which splits came and went, content by group, labels that changed for the same split | explaining a score change that comes from the data, not the model | next | the generation can skip a failed batch and the dataset does not record it |
| 4 | **Scores by label quality:** error numbers for splits with clean and with suspicious labels | knowing whether the model or the label is wrong | later, after 1 | only meaningful once we know which rules are right |
| 5 | **Content map of the training data:** road type, night, rain, class, distance; where it is thin | what to record or label next | later | parts come with DC-5 and the loss table of `split_quality` |
| 6 | **Less weight instead of leaving out** | keeping the amount while trusting good labels more | later | the training supports separate pools with weights; needs a training run to prove a gain |
| 7 | One overall quality score per split | - | no | hides the reason, and nobody can act on it |
| 8 | Automatic search for the best limit | - | no | would tune on noise |

**Rule for all:** test sequences may be looked at and corrected, but never decide what is trained on, nor a limit.

## Decided
2027-01-01, owner: "Please proceed with your most valuable suggestions". Order: **1 review queue** (plan, review of the plan, build; starts after `split_quality` is pushed), then **2 probably missing labels** as its second source, then **3 compare two dataset versions**. Each ends usable before the next begins.

## Rejected, and why
7 and 8, see the table.

## Checked in the code and what was not checked
Evidence for the generation and training hooks: DQ-1, section 2. Not checked: how the label team takes in a list.

## Doubts and open questions
- In which form does the label team accept corrections (table, tool, ticket)?
- Who would review the cases, and how many per week is realistic?

# G-10 Learned track refiner from points and boxes

Status and result: [README.md](README.md) of this folder. Class: new small model behind the tracker; M (small training); certainty medium for the method, low for our data. **New plan of 2026-12-28 (verdict). Waits.**

## Plan
- **Idea.** Cut out the lidar points of one track over its life, move them into the object frame, let a small network correct all boxes together.
- **Evidence.** [read in a paper by the study] mean IoU 65.70 to 70.18 ([LabelFormer](https://arxiv.org/abs/2311.01444)); points and boxes together beat either alone ([3DAL](https://arxiv.org/abs/2103.05073)). The best published gain for label box quality.
- **Why it waits.** It needs clean tracks (it cannot repair missed, false or swapped objects), manual boxes on whole *tracks* (we have few manual frames per sequence; the count is unknown), and it should only get what the rules of G-3 leave over.
- **Gate.** After G-3: the "perfect box" oracle (manual size and centre for paired boxes) still shows material room, and the owner has counted the manual tracks.
- **Design rule, already now:** it reads boxes and points and writes boxes; it does not import the detector; it lives beside `track_refine`.
- **Effect on 1v5r:** through better labels only. **Export:** none.

## Prediction (write before the test)
None yet; to be written when the gate is reached.

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

## Prompt for Copilot (Terra)
Waits for: G-3 built and measured with material room left in the "perfect box" oracle, and the owner's count of manual tracks. Prompt follows then.

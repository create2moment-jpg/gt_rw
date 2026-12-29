# FP-05: questions to the label team, and the human limit

Status: **ready**. For the owner to send; no Copilot prompt. The answers decide how to read every score.

## Questions
1. Do annotators start from boxes made by a model or tracker, or from an empty scene?
2. Is a box drawn in every frame, or drawn in some frames and filled in between by the tool? Does the tool smooth?
3. Is the size fixed for the whole track? For a parked car, is the position copied?
4. For a fast car: is the box placed on the lidar points, or on the camera image? At which time is the box meant to be right?
5. Up to which distance, and from how many lidar points on, must an object be labelled?
6. Does the annotator see the whole sequence, so also the near frames, when labelling the far ones?
7. How is velocity made: entered, or calculated from positions?

## Labelling twice (40 to 50 clips from the manual training data, never from test)
- Choose by road type (city, country road, motorway), day and night, and at least 10 clips with fast traffic; the choice is made by a fixed random number, not by eye.
- A second person labels them without seeing the first labels. Their agreement by class and distance is the human limit: no system can be shown to be better than that line.
- For 10 clips the far part is labelled **without** access to the near frames. Only this shows how good people are at a distance.

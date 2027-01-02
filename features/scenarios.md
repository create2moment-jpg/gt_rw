# Scenarios

How well do the models follow the objects of one driving situation? Sidebar > Results > **Scenarios**.

A tracker runs on the output of the model. So the page shows first what the tracker gets: is the object there in every frame, in the right place, and which false boxes stay long enough to become an object.

## In short
1. Choose a situation: **Oncoming**, **We turn**, **Slow target**, or your own fields.
2. Choose one to four models. **A** is the one the differences refer to; *Make first* changes it.
3. Press **Show**. With many sequences the first answer takes a minute or two. The same question again is there at once.
4. Read the false boxes first, then the table. Click the name of a measure to see it over the bands, click a value to see its cases.

It needs a results store with at least one model that is matched with the labels ([Sensor state](sensor_state.md)). Nothing is written. No GPU.

## Three questions, step by step

### Is it tracking oncoming vehicles properly?
1. **Oncoming**, and under *Who* choose **Cars** and **Large vehicles**. Parked cars that face us do not count: the object must move.
2. Add the second model, press **Show**.
3. *Steady*: **Seen in every frame** and **Lost for 2 frames or more**. A tracker bridges one missed frame, not several.
4. *Place*: **Position error** says how far off; **Offset along its way** says *behind* or *ahead*. The same offset at every speed is a fixed error of the place, not a delay. Whether the boxes come late says **Late on its way** under *Details*: there the offset grows with the speed.
5. Click **Lost for 2 frames or more**, then the value of the band with the largest number: the cases. The dashed rings are the frames the model missed. **Open in the player** starts there, with the same models.

### How does it work while we turn, slowly or fast?
1. **We turn** starts at 2°/s and has the bands 2 to 6, 6 to 12 and from 12°/s. Other bands: type where each begins, for example `2, 5, 10, 20`.
2. Compare the models **within** a band. Do not compare the bands: much turning also means junctions, low speed and crossing traffic.
3. *Heading* > **In a turn** and, under *Details*, **Late in turns** in milliseconds. The last one needs 20 recordings that turn.
4. All models late by the same amount: look at the labels first ([GT quality](gt_quality.md)).

### And when the target drives 5 to 10 km/h?
1. **Slow target** fills in 5 to 10 km/h. Type other numbers for another range.
2. To compare speeds with each other, clear *Target speed*, set **Split by** to *Target speed* and the bands to `5, 10, 20, 50`.
3. *Found* first: slow objects are often small or half hidden. Then *Place* > **Noise around the offset**: the offline tracker makes the speed from the places, so 0.3 m of noise is about 0.9 m/s between two labelled frames.

## What the numbers say

| Group | What it is for | First |
|---|---|---|
| False boxes | a model that gives more boxes also finds more. *That stay*: over 3 labelled frames or more, counted once each | always shown |
| Found | what the tracker gets in a frame: a box of the right class within 2 m | Found, Not seen at all |
| Steady | one object over time; at least 3 labelled frames | Seen in every frame, Lost for 2 frames or more, Found after |
| Place | an offset stays in the track, noise becomes noise of the speed | Position error, Noise around the offset, Offset along its way |
| Heading | which way the box points | Heading error, In a turn |
| Speed of the model | not used by the offline tracker, so last and closed | under *Details* |

- **The small number** is the difference to A. Bold: its 95 % range leaves out 0. With many numbers on a page some do that by chance. The page names no winner.
- **> 4 m**: more than half of the labels are farther off than that or not seen.
- **few**: under 20 recordings or 50 labels. The value is shown, without a range.
- **–**: nothing to measure it on. It is never a 0.
- **Another model has them too**: staying false boxes that two models share are more likely a missing label than a fault of the model.
- **Misses with a box under the limit** (*Steady* > *Details*): the box is there, its score is too low. The score limit repairs these, not training.

## More
- **More > condition in SQL:** one more condition as in [Query & cohorts](query_and_cohorts.md), for example `road_place = 'lane'`.
- **More > score limit:** *same number of false boxes as the first* compares the models at equal false boxes. Use it when one model simply gives more boxes.
- **An older matching** is refused with the button *Match again*. That needs no GPU, and the old one stays.

## What it cannot say
- Everything is measured against the label. Labels are about half a second apart, and their speed covers about one second: a sudden turn or stop is smoothed.
- Our turn rate is that of the frame, not that of the seconds the model remembers.
- Lane and direction are estimates from the path we drove. For vehicles that bend, the heading says little.

Behind the page: `POST metrics/scenarios` and the command `python -m sensor_state scenarios` with the same fields.

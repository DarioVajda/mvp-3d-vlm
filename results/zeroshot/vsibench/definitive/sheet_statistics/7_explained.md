# Experiment 7: what the sheet statistics mean

An explanation of `7_simplified.md` in this folder: pipeline_v4's sheets against gold (287 scenes, 5,125 questions),
as `sheet_statistics.py` wrote them at `dcc25af` (`7.md`) and `7_analysis_simplifyer.py` simplified them. Each table
gets a short explanation of what it measures, then one line per row on what the result suggests, then an overall
reading. Every number here is in `7_simplified.md`, or is worked out from its numbers.

## How to read every table

- **mean, median, p10, p90**: p10 / p90 are the values that 10% / 90% of cases fall below. **n** is how many things
  were measured (questions, scene × class pairs, objects or scenes). When every row of a table has the same n, it is
  given once above the table.
- **"-"** marks a number taken out because it says little (see `7_analysis_simplifyer.py`).
- **(%) rows are yes/no measures, not counts.** Each case is 1 (yes) or 0 (no), and the table multiplies by 100, so the
  mean is the share of cases that said yes. For example, "empty sheet (%)" with mean 5.8 means 5.8% of the questions
  have an empty sheet, not 5.8 rows. Only the mean is kept for them.
- **Ratios** are pipeline ÷ gold: 1 is right, above 1 means the pipeline's number is too large. Only the median and
  percentiles are kept, because averaging ratios pulls the result upward (2× and 0.5× average to 1.25, not 1).
- A **row** is one object line in the pipeline's sheet. **Gold** means VSI-Bench's labelled boxes. A **named class** is
  an object type the question mentions (room, wall, floor and ceiling are left out).

---

## 1. The sheets as the model sees them (one per question)

**What it is:** how many object lines the sheet shown to the model has.

- **pipeline rows**: median 3, 90% of questions have 8 or fewer. → The sheets are short.
- **pipeline rows of named objects**: mean 3.3, 0.4 fewer than all rows. → The other lines are room, wall, floor or
  ceiling rows. p10 = 0 means at least 10% of questions have no row for any named object. Questions that name no
  object, such as room size, count here too.
- **empty sheet**: 5.8% of questions. → In these, the model only reads "the detector did not find…".
- **with relations**: 23.3% of questions. → Relations are only added to distance and direction questions, and only when
  every named object has a row, so most questions never get them.

**Overall:** the sheets are short, typically a few objects. About one question in 17 gets no objects at all.

## 2. Object sizes (matched objects)

**What it is:** each pipeline row that could be paired with a gold object of its class (in aligned scenes only), and
how its box compares with the gold box.

- **longest side ratio**: median 0.98, p10 0.49, p90 1.80. → The typical box is the right length, but 10% are under
  half of gold's and 10% are over 1.8×.
- **height ratio**: median 0.95. → Heights are about right in the typical case, with a similar spread.
- **shorter horizontal ratio**: median 1.17, p90 3.2. → The thin side is too thick. Likely reasons:
  - pipeline boxes follow the axes, so an object turned at an angle gets a box wider than itself;
  - depth noise thickens thin objects.
- **volume ratio**: median 1.19, p10 0.06, p90 7.1. → The typical box is about 20% too large in volume, mostly from
  the thin side. The very wide spread comes from multiplying three ratios, which multiplies their errors.
- **over 1.5× (longest side)**: 15.1% of matched objects. → One box in seven is clearly inflated.

**Overall:** the typical box is close to right. The problems are the wide spread and the thick short side. Inflation
affects a minority of objects, and section 9 shows which ones.

### 2b. Trimmed boxes (the ones the relations use)

**What it is:** the same comparison, but for boxes cut to the 10th–90th percentile of each object's points. The
relations (section 7) measure distances between these boxes.

- **trimmed longest side ratio**: median 0.63. → Trimmed boxes are about a third shorter than gold.
- **trimmed height ratio**: median 0.54, p10 0.06. → Heights are halved, and some boxes are almost flat.
- **trimmed shorter horizontal ratio**: median 0.65, p90 1.78. → Shrunk in the typical case, though some thin sides are
  still inflated.

**Overall:** trimming goes too far. If the points were spread evenly, a 10–90% cut would keep 80% of each side; it keeps
about 63%, so the points must be bunched up. Smaller boxes leave larger gaps between them, which fits the relations
stating distances longer than gold's (section 7).

## 3. Detection (per question)

**What it is:** does the shown sheet have at least one row for each class the question names?

- **every named object found**: 59.2% of questions. → 41% of questions are missing at least one object they need.
- **The line below the table**: 78.1% of (question, class) pairs found. → About three objects in four are found.

**Overall:** recall per object is decent, but questions name several objects and misses add up, so only 59% of
questions are complete. That is the biggest single loss.

### 3b. Classes found least often (at least 10 scenes)

**What it is:** for each class, the share of scenes (where gold has it) in which the pipeline has at least one row.

- **ceiling light**, 10% of 29 scenes: the worst and one of the most common. Likely cause: forward-facing cameras
  rarely see the ceiling.
- **stove**, 46% of 28: a built-in appliance that blends into the counter.
- **computer mouse**, 50% of 16: small desk object.
- **telephone**, 57% of 23: small desk object.
- **cup**, 60% of 10: small household object.

**Overall:** the misses are of two kinds: small handheld objects, and objects that blend into the room. Common
furniture is not on the list.

## 4. Counts and matching (per scene × named class)

**What it is:** for each scene and class, rows compared with gold objects. After aligning the scene to gold, each row
is checked against gold: a row within 0.5 m of a gold box is "near" it.

- **rows − gold (signed)**: mean +0.30, median 0, p10 −1, p90 +3. → A slight overcount, with errors in both directions.
- **|rows − gold|**: median 1, p90 3. → Typically off by one.
- **count equal**: 33.2% of scene × class pairs. → Only a third of counts are exactly right.
- **gold missed**: 0.79 per class. → Gold objects with no row near them.
- **gold split**: 0.25 per class. → Gold objects with two or more rows near them, i.e. duplicates.
- **false rows**: 0.75 per class. → Rows near no gold object of their class. Some are probably real objects placed
  more than 0.5 m off (section 6's errors are about that size), not pure hallucinations.
- **merged rows**: 0.09 per class. → One row covering two gold objects is rare.
- **1,081 rows of classes gold has no object of**: classes the questions name but gold has no box for in that scene.
  They can't be judged.

**Overall:** misses (0.79) and extra rows (false 0.75 + split 0.25) roughly cancel. That is why the signed difference
is near 0 but only 33% of counts are exact. Counting questions suffer from this. Merging objects is not the problem;
missing and duplicating them is.

## 5. Alignment and scale (per scene)

**What it is:** each scene's pipeline sheet is fitted onto gold with a turn around the vertical, a shift and a scale
factor (211 of 287 scenes could be aligned). The fitted scale shows what v4's metres should have been. Each row is one
of v4's scale estimates divided by that: above 1 means v4's metres come out too long.

- **median (used) estimate**: median 1.08, p10 0.81, p90 1.56. → The scale v4 actually uses makes distances and sizes
  about 8% too long in the typical scene, and 56% or more too long in 10% of scenes.
- **priors estimate**: median 0.92. → On its own it typically comes out about 8% too short.
- **room height estimate**: median 1.10. → Typically 10% too long. Possibly the room looks shorter than it is when 16
  frames barely see the ceiling.
- **door height estimate**: median 1.22, only 121 scenes. → The worst, typically 22% too long. Possibly the door rows
  are shorter than the real doors.
- **floor found**: 97.9% of scenes. → The upright frame could use a fitted floor almost everywhere.

**Overall:** v4's scale is a clear systematic error: the estimate it uses is about 8% too large. The three estimates
disagree in direction (priors too short, room and door heights too long), and their median follows the two that are
too long.

## 6. Positions

**What it is:** how far each matched object's centre is from its gold centre after alignment.

- **Held out** means the scene was fitted without this object's class, so the object can't pull the fit toward itself.
- The fit applies no scale correction, so v4's scale error counts, except in the last row.

Rows:

- **held out: position error**: median 0.47 m, p90 1.09 m.
- **held out: horizontal error**: median 0.39 m. → Most of the error is horizontal.
- **held out: vertical error**: median 0.16 m. → Height above the floor is fairly reliable.
- **held out, scale fitted: position error**: median 0.33 m. → With scale removed, the error left is in the layout
  itself, so scale accounts for about 0.14 m of the 0.47.

**Overall:** objects are typically about half a metre from where they should be, and about a third of that comes from
the scale. These numbers are biased low: objects placed more than 0.5 m off count as missed or false in section 4,
not here.

### 6b. Distances without any alignment

**What it is:** for two classes that each have exactly one gold object, the pipeline's distance between them against
gold's. This needs no alignment, so it covers every scene, and it is what distance questions depend on.

- **centre distance relative error**: median 23%, p90 95%. → On VSI-Bench's MRA scale, a 23% error alone would earn
  about 60 out of 100.
- **closest-point gap error**: median 0.46 m, mean 0.91 m, p90 2.4 m. → This is the quantity absolute-distance
  questions ask about. The mean is twice the median, so some pairs are badly wrong.

**Overall:** distances are off by about a quarter, with a heavy tail.

## 7. The relations (questions that get them)

**What it is:** the computed lines appended to the sheet (a stated distance, the closest object, a direction), checked
against the right answer.

- **MRA of the stated distance**: 37.1 out of 100 (507 questions). → Weak.
- **stated − gold closest-point**: median +0.17 m, p10 −1.77 m, p90 +1.41 m. → Stated distances tend to be too long,
  which fits the shrunken trimmed boxes (2b) and the 8% scale error (5). The spread is wide.
- **closest object right**: 49.5% of questions (4 options, so chance is 25%).
- **direction right**: 79.8% of questions.

**Overall:** direction relations are good; distance relations are weak. If the model trusts these lines, they set the
level for those questions.

## 8. Fixed rules (no model)

**What it is:** a simple rule answers each question from the sheet alone and is scored like VSI-Bench.

- **Applies** is the share of questions where the sheet has what the rule needs.
- The **score** counts 0 where the rule doesn't apply, so "score ÷ applies" is its accuracy when it does apply.
- **Gold: score** is the same rule on the gold sheet: a perfect sheet.

Rows:

- **appearance order**: applies 48%, score 31 (65 when it applies). No gold score, because gold sheets have no frames.
- **absolute distance**: applies 61%, score 22 (37 when it applies); gold 91.5.
- **counting**: applies 89%, score 31 (35 when it applies); gold 99.
- **direction easy**: applies 51%, score 42 (82 when it applies); gold 97.
- **direction hard**: applies 49%, score 38 (76 when it applies); gold 98.
- **direction medium**: applies 52%, score 43 (82 when it applies); gold 98.
- **relative distance**: applies 67%, score 34 (51 when it applies); gold 98.
- **object size**: applies 79%, score 41 (52 when it applies); gold 100.

**Overall:** the gold scores are about 90–100, so the rules are sound and the whole gap comes from the sheet. Each task
fails in its own way:

- **Direction**: the problem is coverage (about 50%); when it applies, it is accurate (about 80%).
- **Counting**: the opposite. Coverage is 89%, but counts are wrong (35).
- **Size and absolute distance**: both coverage and accuracy are weak.

These are reference points for experiment 3: a model reading the pipeline sheet should at least match them.

## 9. Breakdowns

Each cell is the mean, with n in brackets.

### By dataset: the sheets

- **every named object found**: ScanNet 74%, ARKitScenes 57%, ScanNet++ 40%. → ScanNet++ is by far the hardest for
  detection.
- **empty sheet**: ScanNet 2.9%, ARKitScenes 7.0%, ScanNet++ 8.6%. → Same order.

### By dataset: counts

- **|rows − gold|**: ARKitScenes 1.0 < ScanNet 1.5 < ScanNet++ 2.0.
- **count equal**: ARKitScenes 37.5%, ScanNet 34.7%, ScanNet++ 25.8%.
- **gold missed**: 0.51 / 0.50 / 1.50. → ScanNet++ misses three times as much.
- **gold split**: highest on ScanNet (0.32).
- **false rows**: highest on ScanNet (0.94).

ScanNet++'s problem is misses; ScanNet's is extra rows; ARKitScenes counts best.

### By dataset: sizes and positions

- **over 1.5×**: ARKitScenes 5.2%, ScanNet 24.7%, ScanNet++ 6.8%. → Inflated boxes are mostly a ScanNet problem.
  ScanNet is also half of all matched objects (961 of 1,974), so the pooled 15.1% is mostly ScanNet's.
- **held-out position error**: about the same everywhere (0.56–0.62 m).

### By object size

- **over 1.5×**: small 26%, medium 18%, large 2.3%. → Small objects are inflated most: a few centimetres of noise is a
  large fraction of them.
- **held-out position error**: small 0.42 m, medium 0.59 m, large 0.70 m. → Larger objects are placed worse. Partly
  this is because a large object can be matched even with its centre far from gold's (the 0.5 m margin is measured to
  the box, not the centre).

### By frames the row was detected in

- **over 1.5×**: 1 frame 5.7%, 2–3 frames 17.4%, 4–7 frames 25.7%. → The more frames a row merges, the more often its
  box is inflated. Points from different frames don't line up perfectly, and a full-extent box takes in all of that
  spread.
- **held-out position error**: 0.64 / 0.57 / 0.56 m. → Positions get slightly better with more frames.

### The problems found

24 warnings, all of one kind: a class's rows differ between two sheet folders of the same scene. `7.md` lists each.

---

## In short

The pipeline's biggest losses are:

1. Incomplete sheets: 41% of questions miss a named object, and ScanNet++ is the worst.
2. Wrong counts: only 33% exact, from misses and duplicates that cancel.
3. A metric scale about 8% too large, because the room- and door-height estimates come out too long.

Typical box sizes are fine. Inflation is concentrated in small objects, rows merged from several frames and ScanNet.
Trimming for the relations shrinks boxes too much.

const docx = require('docx');
const { Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow,
        TableCell, WidthType, AlignmentType, ShadingType, LevelFormat,
        BorderStyle } = docx;
const fs = require('fs');

const W = 9026;                      // A4 content width in DXA (11906 - 2*1440)
const P = (text, opts = {}) => new Paragraph({
  children: [new TextRun({ text, font: 'Arial', ...(opts.run || {}) })],
  spacing: { after: opts.after === undefined ? 160 : opts.after, line: 276 },
  ...opts.para,
});
const H1 = (t) => new Paragraph({ text: t, heading: HeadingLevel.HEADING_1 });
const H2 = (t) => new Paragraph({ text: t, heading: HeadingLevel.HEADING_2 });
const BULLET = (t) => new Paragraph({
  children: [new TextRun({ text: t, font: 'Arial' })],
  numbering: { reference: 'bullets', level: 0 },
  spacing: { after: 90, line: 276 },
});
const CAP = (t) => new Paragraph({
  children: [new TextRun({ text: t, size: 19, italics: true, font: 'Arial' })],
  spacing: { before: 90, after: 240 },
});

function table(cols, header, rows) {
  const cell = (text, { bold = false, shade = null, align = null } = {}, w) =>
    new TableCell({
      width: { size: w, type: WidthType.DXA },
      shading: shade ? { type: ShadingType.CLEAR, fill: shade, color: 'auto' } : undefined,
      margins: { top: 60, bottom: 60, left: 90, right: 90 },
      children: [new Paragraph({
        children: [new TextRun({ text, bold, size: 19, font: 'Arial' })],
        alignment: align || AlignmentType.LEFT,
        spacing: { after: 0, line: 240 },
      })],
    });
  return new Table({
    columnWidths: cols,
    width: { size: W, type: WidthType.DXA },
    rows: [
      new TableRow({
        tableHeader: true,
        children: header.map((h, i) =>
          cell(h, { bold: true, shade: 'EFEFEF',
                    align: i === 0 ? AlignmentType.LEFT : AlignmentType.RIGHT }, cols[i])),
      }),
      ...rows.map((r) => new TableRow({
        children: r.map((c, i) =>
          cell(String(c), { align: i === 0 ? AlignmentType.LEFT : AlignmentType.RIGHT }, cols[i])),
      })),
    ],
  });
}

const body = [];
const add = (...xs) => xs.forEach((x) => body.push(x));

/* ------------------------------------------------ title block */
add(
  P('Final Report: Predicting Baltimore 311 Service Request Resolution Time',
    { run: { bold: true, size: 30 }, after: 60 }),
  P('EN.553.402 / 553.602 - Research and Design in Mathematics: Data Mining', { after: 40 }),
  P('Team Name: Chingu', { after: 40 }),
  P('Team Members: Manikrishneshwar Sasidhar, Yeo Eun Yoon', { after: 240 }),
);

/* ------------------------------------------------ 1. research question */
add(H1('Research Question'),
P('The project examines whether information available at the moment a Baltimore 311 service request is filed can predict how long that request will take to resolve, which of those factors carry the predictive information, and whether predictive performance differs across request types and neighborhoods. A resident who files a request is told a deadline rather than an estimate, so the practical form of the question is whether the city\'s own records support a better estimate than the deadline and the request type already provide.'),
P('Three sub-questions follow from that. First, can any model improve on the simplest rule a city could deploy, which is to quote the historical median resolution time of the request type. Second, if a model does improve on that rule, which information produces the improvement. Third, where does the remaining error fall, and is its distribution across neighborhoods consistent with chance.'),
P('The answer to the first question is yes, by about 1.5 days of mean absolute error. The answer to the second turned out to be narrower than expected and is the central result of this report: almost all of that improvement is carried by a single administrative column. The answer to the third is that the error is not distributed by chance, and the neighborhoods where the model is least accurate are the neighborhoods that already wait longest.'));

/* ------------------------------------------------ 2. motivation */
add(H1('Motivation and Significance'),
P('Baltimore 311 handles roughly one million service requests a year, covering trash collection, illegal dumping, rodent and pest complaints, water and sewer faults, and housing conditions. These are the conditions through which municipal service quality is experienced directly, and delays in resolving them have consequences for environmental quality and public health.'),
P('A reliable estimate of resolution time has two uses. For a resident, it converts an administrative deadline into an expectation that reflects what actually happens to requests of that kind in that place. For the city, systematic differences between predicted and actual resolution times identify where the standard process is not working as designed. The second use is the one this report develops furthest, because the places where the model is wrong turn out to be informative in their own right.'),
P('The project is observational. Every relationship reported below is an association in administrative records. Reporting behavior, request volume, agency workload, and data quality differ across neighborhoods, and any of those can produce a difference in recorded resolution time without any difference in service delivery. No causal claim is made at any point.'));

/* ------------------------------------------------ 3. data */
add(H1('Data and Preparation'),
H2('Sources and scope'),
P('The primary data are the Baltimore City 311 Customer Service Requests annual datasets published through Open Baltimore. The proposal planned to use 2024 and 2025 and to expand to other years if needed. Both of those years are used, and 2023 was added late in the project for a specific purpose described below. A second city, Louisville Metro, was added as an external check.'),
P('The proposal also planned to restrict attention to environmental and housing requests. That restriction was dropped. Removing the 311 call center, whose records measure the duration of a telephone call rather than service work, and removing requests the city generates for itself, already isolates resident-initiated service jobs; restricting further would have discarded request types that behave similarly and would have reduced the sample without a corresponding gain.'),
H2('Cleaning'),
P('The same cleaning procedure was applied to every Baltimore year. Requests flagged as duplicates or as transferred to another agency are removed, as are requests handled by the 311 call center agency and requests generated proactively by the city. Only closed requests with a recorded close date are retained. Resolution times that are negative, or longer than 365 days, are removed. A final restriction keeps requests whose city deadline falls between 0 and 120 days, which excludes a small number of records with deadlines that are missing or implausible.'),
P('The procedure retains a near-identical share of each year, which is evidence that the rules are not tuned to one year\'s peculiarities. Louisville was cleaned on the same principles, adapted to its schema: it has no duplicate or transferred status and no proactive flag, and its information-call records are identified by a request-name prefix rather than by agency.'),
table([4426, 2300, 2300],
  ['Stage', '2023', '2024 and 2025'],
  [
    ['Raw records', '1,025,029', '2,013,191'],
    ['After removing duplicates and transfers', '985,531', '1,914,411'],
    ['After removing call-center records', '655,473', '1,259,614'],
    ['After removing city-generated jobs', '497,243', '957,169'],
    ['Closed, with a plausible duration', '483,406', '931,339'],
    ['Used for modelling', '480,552', '923,522'],
  ]),
CAP('Table 1. Rows surviving each stage of cleaning. The 2024 and 2025 files were cleaned jointly. The procedure retains 46.9 percent of the 2023 records and 45.9 percent of the 2024-2025 records, which is evidence that the rules are not tuned to one year. The modelled Baltimore set is 923,522 requests, 489,223 from 2024 and 434,299 from 2025. Louisville is cleaned on the same principles, but its funnel has different stages and is not directly comparable stage by stage; it yields 96,313 requests from 2024 and 120,731 from 2025.'),
H2('A third year'),
P('The 2023 data were obtained part-way through the final analysis, from the Open Baltimore ArcGIS feature service, because a question had arisen that two years of data could not answer. The download comprises 1,025,029 records with no duplicate primary keys and complete calendar coverage. The service returns timestamps as epoch milliseconds rather than as the formatted strings the annual comma-separated files contain; the conversion was verified against records that survive in the cleaned 2024 file and introduces no shift. One difference is recorded: the 2023 neighborhood field contains 804 values absent from 2024 and 2025, a mixture of superseded neighborhood names and address text, covering 1.81 percent of 2023 rows. Every neighborhood value used in 2024 and 2025 is present in 2023.'));

/* ------------------------------------------------ 4. methods */
add(H1('Methods'),
H2('The prediction problem'),
P('For a request filed at time O and closed at time C, the response is the resolution time T = C - O, measured in days. The distribution of T is positive and strongly right skewed: the 2024 median is 3.02 days and the mean 13.9 days. All models are therefore fit to log(1 + T), and predictions are converted back to days with the inverse transform before scoring, because the comparison specified in the proposal is expressed in days.'),
P('That back-transformation has a consequence worth stating explicitly, because it determines what the models estimate. A least-squares fit on the log scale estimates the conditional mean of log(1 + T); applying the inverse transform to that fitted value returns an estimate of the conditional median of T, not of its conditional mean. Mean absolute error is the metric minimized by a conditional median, so MAE is the coherent headline metric for this specification. Root mean squared error and the coefficient of determination on the day scale are reported alongside it, but both are dominated by the small number of very long requests and neither is the quantity these models are fit to optimize.'),
H2('Features and the split'),
P('Predictors are restricted to information available when the request is filed. Status, last activity date, and outcome are excluded, since none is known at filing. The city deadline, defined as DueDate minus CreatedDate, is known at filing and is included.'),
P('Two feature sets are compared. Set A contains the request type, the deadline, and the month, weekday, and hour of filing: exactly the columns the linear regression uses. Set B adds agency, method of receipt, neighborhood, council district, and coordinates. Request types with fewer than 200 training requests are pooled into a single category.'),
P('Models are fit on 2024 and evaluated once on 2025. October through December 2024 is held out from the training year to select tree settings, so that no information from the test year enters model selection. The same protocol was applied one year earlier, fitting on 2023 and scoring on 2024, for the validation analysis reported below.'),
H2('Models'),
P('Four methods are compared, as proposed. The median baseline assigns every 2025 request either a single 2024 median or the 2024 median of its own request type; the second of these is the reference every later model is measured against, since it is the simplest rule a city could actually deploy. The linear regression is fit on the log scale with request type, month, weekday, and hour entering as separate levels and the deadline as a single slope. The random forest averages 300 deep trees grown on bootstrap samples and random column subsets, and represents each category by an integer code. Gradient boosting, implemented with XGBoost, adds shallow trees in sequence and partitions category levels natively rather than through a code.'),
H2('Evaluation and uncertainty'),
P('The mid-semester report compared models by point estimates alone. Every comparison in this report carries an interval, and the interval is constructed to respect the structure of the data. Requests filed on the same day share weather, staffing, and backlog, so their errors are not independent, and an interval that assumes independence will be too narrow.'),
P('Comparisons are therefore made with a paired day-block bootstrap. Because competing models score exactly the same test requests, the difference in their mean absolute errors is itself a sample mean of per-request differences, which makes the comparison far more precise than either model\'s error separately. Resampling whole calendar days rather than individual requests then restores the dependence within a day. Comparing the two schemes on the eight headline comparisons gives a median design effect of 3.18, with a range of 2.18 to 5.19: an independence assumption understates the standard error of these comparisons by about a factor of three.'),
P('Where many groups are tested at once, as in the neighborhood analysis, the Benjamini-Hochberg procedure controls the false discovery rate at 5 percent, and group estimates are additionally shrunk toward the overall mean by an empirical-Bayes factor estimated by the method of moments.'));

/* ------------------------------------------------ 5. results */
add(H1('Results'),
H2('Model comparison'),
P('Every row below is scored on the same 434,299 requests from 2025, with models fit on 2024. The random forest is reported on set B and gradient boosting on set A, each being the more accurate of its two feature sets. All of these figures reproduce the mid-semester results to within 0.001 days under a re-run that asserts the agreement.'),
table([3226, 1000, 1200, 1200, 1200, 1200],
  ['Model', 'Features', 'MAE (days)', 'RMSE', 'R² (days)', 'R² (log)'],
  [
    ['2024 mean, every request', 'n/a', '18.30', '36.86', '-0.002', '-0.563'],
    ['2024 median, every request', 'n/a', '14.71', '38.88', '-0.115', '-0.035'],
    ['Median per request type', 'n/a', '11.92', '35.96', '0.047', '0.264'],
    ['Linear regression', 'A', '11.59', '35.87', '0.051', '0.315'],
    ['Random forest', 'A', '10.84', '34.42', '0.126', '0.332'],
    ['Random forest', 'B', '10.49', '33.72', '0.161', '0.360'],
    ['Gradient boosting', 'A', '10.41', '33.94', '0.151', '0.358'],
    ['Gradient boosting', 'B', '10.83', '34.60', '0.117', '0.354'],
    ['Gradient boosting, restricted splits', 'B', '10.47', 'n/a', 'n/a', 'n/a'],
    ['Gradient boosting, MAE objective', 'B', '11.16', '35.45', '0.073', '0.298'],
  ]),
CAP('Table 2. 2025 test scores. The reference rule is the median per request type, at 11.92 days.'),
P('The paired comparisons, with intervals, are the form in which these differences should be read.'),
table([3700, 1500, 2200, 1626],
  ['Comparison', 'Difference', '95% interval', 'Significant'],
  [
    ['Boosting (A) vs type median', '+1.506', '[+1.432, +1.579]', 'yes'],
    ['Forest (B) vs type median', '+1.427', '[+1.307, +1.524]', 'yes'],
    ['Regression vs type median', '+0.325', '[+0.279, +0.375]', 'yes'],
    ['Boosting (A) vs forest (B)', '+0.079', '[-0.018, +0.178]', 'no'],
    ['Set B added to the forest', '+0.355', '[+0.294, +0.412]', 'yes'],
    ['Set B added to boosting', '-0.417', '[-0.478, -0.360]', 'yes'],
    ['Restricted category splits on set B', '+0.359', '[+0.326, +0.391]', 'yes'],
    ['MAE objective instead of squared error', '-0.336', '[-0.387, -0.290]', 'yes'],
  ]),
CAP('Table 3. Paired differences in 2025 test MAE, in days. A positive value means the change reduces error. Intervals are the paired day-block bootstrap with 4,000 resamples over 363 calendar days.'),
P('Three readings follow. Both tree models clear the reference rule by about 1.5 days, where the linear regression clears it by about a third of a day. The two tree models are not distinguishable from each other: the difference is 0.079 days and the interval covers zero. And the same seven columns that help the forest hurt boosting, with both effects comfortably significant and of opposite sign.'),
H2('What the tree advantage rests on'),
P('The 1.5-day improvement invites the interpretation that the trees are capturing nonlinear relationships and interactions among many predictors. A controlled comparison shows that interpretation to be too generous. Louisville Metro publishes a comparable 311 feed but does not publish a deadline, and its timestamps are recorded as dates without a time, so neither the deadline nor the filing hour has a Louisville counterpart. On Louisville, every tree is worse than the per-request-type median: the random forest by 0.154 days and gradient boosting by 0.634 days, against a reference of 20.251 days.'),
P('That result alone cannot distinguish a difference between the cities from a difference between the available columns. Refitting the Baltimore models on the Louisville-matched feature set separates them. Removing the deadline and the filing hour reduces the boosting advantage from 1.506 days to 0.117 days, and reverses the random forest, which now loses to the lookup table by 0.100 days with an interval of [+0.032, +0.166]. Baltimore without a deadline reproduces Louisville\'s result, and the Baltimore and Louisville random-forest figures are close enough that their intervals overlap substantially.'),
P('The conclusion is that nonlinear structure is present, but it is almost entirely structure in one administrative column together with what the trees extract from it beyond a linear fit, rather than a broad web of interactions among many predictors. The deadline is itself largely determined by the request type: about 91 percent of its variation is attributable to type. What the trees add is the within-type use of that deadline.'),
H2('Where the error falls'),
P('An overall MAE of 10.4 days averages over cases that are not comparable. Pothole pickup requests close on creation and have an MAE near 0.01 days; traffic sign requests have an MAE of 122.6 days with an interval of [112.7, 132.7]. Reporting a single figure conceals this.'),
P('For neighborhoods the question is harder, because a neighborhood that files more of the slow request types will show a higher error without the model being any worse there. The observed error of each neighborhood was therefore decomposed into the part predictable from its request-type composition and a remainder specific to the place. Across 206 neighborhoods with at least 500 test requests, raw MAE ranges from 5.82 to 23.96 days. Removing the composition effect does not narrow that range; it widens it, to between -7.23 and +11.51 days, and the covariance term between the two components is strongly negative. Composition was masking the differences between places rather than creating them. After empirical-Bayes shrinkage, 55 of the 206 neighborhoods remain significant under Benjamini-Hochberg control, 23 worse than average and 32 better.'),
P('The model is also optimistic almost everywhere, predicting shorter resolutions than occur: in 186 of the 206 neighborhoods, of which 170 survive the multiplicity correction, against 10 in the opposite direction. The neighborhood-specific error correlates with how long that neighborhood already waits, at a Spearman correlation of 0.460 with an interval of [0.346, 0.559] against mean resolution time, and 0.367 against median resolution time. The neighborhoods where the model is least accurate are the neighborhoods already waiting longest. This is an association in administrative records and is reported as one, but it is the finding with the clearest policy relevance in the project.'),
H2('Temporal drift and recalibration'),
P('Every model is systematically late over September to November 2025. The mean log residual for gradient boosting rises from about 0.028 over the stable months of the first half of the year to 0.284 over that quarter. A prequential correction was tested against this: for a request filed in month m, the correction added to its log prediction is the mean log residual over months strictly before m, which uses no future information and is a scheme a city could actually run.'),
P('Judged on one test year the correction produces a clean dissociation. It significantly reduces drift, by 0.069 in the September-to-November residual and by 0.025 in the standard deviation of the monthly residual across the year, while significantly worsening mean absolute error by 0.045 days. Accuracy and stability move in opposite directions, which is why the question of whether recalibration helps cannot be settled by an average.'),
P('The third year makes this a replication rather than a single observation, and the replication changes the recommendation. The autumn rise does not recur: fitting on 2023 and scoring on 2024, the September-to-November residual is 0.072 against 0.110 over the stable months of that year, a difference of -0.037 rather than +0.255. July and August are genuinely the slow season in all three years, but 2023 and 2024 both come back down through the autumn and 2025 does not. On 2024, a year without drift, the same recalibration significantly worsens mean absolute error, by 0.124 days, and significantly worsens month-to-month stability as well, by 0.018. The sign of its effect on stability flips between the two years. Recalibration is therefore not a sensible default; it requires a drift detector in front of it.'),
H2('Validation and the stability of the model ordering'),
P('The mid-semester report observed that the October-to-December 2024 validation quarter had ranked model choices in the opposite order from the 2025 test year, and proposed replacing the validation design with a rolling-origin scheme. That proposal was tested rather than assumed. Five candidate schemes built from 2024 alone, including rolling origin with and without an embargo gap, were each used to rank seven configurations whose 2025 result is known. None of the five picks the configuration that wins on 2025, and every rank correlation is negative or indistinguishable from zero, the best being 0.036.'),
P('The explanation offered at the time was that a scheme built inside one year measures generalization across months while the test year measures it across years. That explanation was a conjecture, and it is the reason the 2023 data were obtained. With three years it can be tested, and it does not survive.'),
table([3900, 1500, 1400, 2226],
  ['Comparison', 'Spearman ρ', 'Regret', 'Picks the winner'],
  [
    ['2024 result predicting the 2025 result', '-0.179', '+0.753', 'no'],
    ['2023→2024 validation predicting 2025', '-0.536', '+0.753', 'no'],
    ['Within-2023 validation predicting 2024', '+0.536', '+0.000', 'yes'],
    ['Best of the five within-2024 schemes', '+0.036', '+0.078', 'no'],
  ]),
CAP('Table 4. Each row scores one ranking against a ranking obtained under the same honest protocol. Regret is how much worse, in 2025 test MAE, the chosen configuration is than the best available.'),
P('Three things follow. A validation scheme that spans a year boundary does not help; it scores -0.536, worse than the best within-2024 scheme. The mid-semester design is exonerated: shifted back one year, the identical scheme ranks the 2024 outcome at 0.536 and selects the true winner with zero regret. And the reason both of those hold is the first row: two clean across-year experiments, run a year apart under the same protocol, agree at -0.179. The ordering of these seven models does not persist from one year to the next, so no validation design can recover it. The failure is a property of the problem, not of the method that exposed it.'),
P('A single configuration drives this. Gradient boosting trained to minimize absolute error is the best of the seven on 2024, at 8.980 days, and the worst on 2025, at 11.162 days. It wins in 11 of 12 months on 2024 and loses in all 12 on 2025. The reversal is concentrated in June through August rather than in the drifted autumn quarter, which holds 28.3 percent of the usable 2025 requests but only 20.3 percent of the total gap. The temporal drift and the ranking reversal are two distinct respects in which 2025 differs from the preceding years, and they are not the same phenomenon.'));

/* ------------------------------------------------ 6. interpretation */
add(H1('Interpretation'),
P('Taken together the results describe a prediction problem with a thin and unstable signal, and they are more informative about the limits of the exercise than about the merits of any one model.'),
P('The models do work in the ordinary sense. Both tree models reduce mean absolute error by about 1.5 days relative to the rule a city would most plausibly deploy, and that reduction is comfortably significant. But the improvement rests on one column, and on a column the city itself assigns. Once the deadline is removed the random forest performs worse than a lookup table. The practical reading is that the deadline is a useful and underused signal, and that a city without one has little to gain from a tree model over a per-type median.'),
P('That thinness also explains the instability. If seven configurations are largely re-expressing the same information from the same column, the real differences between them are small relative to how much a year can change, and a validation scheme has very little to detect. This reconciles two findings that otherwise look unrelated: the models are statistically indistinguishable from one another on the test year, and their ordering does not survive a change of year.'),
P('The subgroup results are the exception, in that they are stable and interpretable. The model is optimistic nearly everywhere, and it is most optimistic and least accurate in the neighborhoods that already wait longest. Because the places with the longest waits are also the places where the standard process most often does not apply, the error is itself a measure of where the process breaks down. That is a more useful output of this project than a marginal improvement in average accuracy, and it does not depend on which of the two tied tree models is used: the neighborhood-specific errors from the forest and from boosting correlate at 0.974.'));

/* ------------------------------------------------ 7. limitations */
add(H1('Limitations and Sources of Uncertainty'),
BULLET('Censoring and selection. Requests still open at the time of extraction are dropped, 20,469 of them in Baltimore. These are right-censored rather than missing, and dropping them removes disproportionately slow requests, which biases the estimated resolution-time distribution downward. The effect is larger in Louisville, where about 10 percent of non-information requests were still open and a further 6 percent of closed requests exceeded 365 days, against well under 1 percent in Baltimore. A survival analysis would quantify that bias; it was not carried out, so its magnitude is unknown, and the results should be read as describing requests that close rather than all requests filed.'),
BULLET('Administrative closure. A close date records when a record was closed, not necessarily when the underlying problem was resolved. Request types that close on creation, and types whose records are closed in batches, measure a clerical act rather than service delivery.'),
BULLET('An incomplete test year. The 2025 extract is missing most of April and May, 3,085 and 11,140 requests against roughly 45,000 in other months. Those months are excluded from every drift statistic. If the gap is not missing at random it may also affect which requests appear in neighbouring months, and it is a candidate explanation for the June-to-August reversal described above, though not one this analysis can confirm.'),
BULLET('Associations, not causes. Differences across neighborhoods may reflect reporting behavior, request volume, agency workload, or data quality. No causal interpretation is supported.'),
BULLET('Multiplicity. Neighborhood and request-type results are corrected with Benjamini-Hochberg at a 5 percent false discovery rate; individual uncorrected comparisons in those families should not be read as confirmatory.'),
BULLET('Bootstrap assumptions. The day-block bootstrap assumes calendar days are exchangeable. It accounts for dependence within a day but not for dependence that runs across days, such as a multi-week backlog, so the intervals reported here may still be somewhat narrow.'),
BULLET('Intervals from the second city. The Louisville comparisons were computed with independence-based intervals. Given the design effect of about 3.2 measured on Baltimore, those intervals are likely too narrow by a similar factor, and the smallest of the Louisville differences should not be treated as established until they are recomputed on a day-block basis.'),
BULLET('Vocabulary drift. The 2023 neighborhood field contains 804 values not used in later years, covering 1.81 percent of rows, and request-type vocabularies differ slightly between years. Vocabularies were always built from the training year only, but the mismatch is a source of noise in the across-year comparisons.'));

/* ------------------------------------------------ 8. did not work */
add(H1('Approaches That Did Not Work'),
P('Four approaches were tried and did not produce what was expected. Each is reported because the reason for the failure is informative.'),
BULLET('Rolling-origin validation. Proposed in the mid-semester materials as the first step toward fixing model selection. Five schemes were tested and none ranks the 2025 outcome; the best rank correlation is 0.036. Extending validation across a year boundary, tested afterwards with the 2023 data, is worse still at -0.536. The approach fails because the quantity it is meant to estimate is not stable, not because the schemes are poorly constructed.'),
BULLET('Matching the training objective to the evaluation metric. Training gradient boosting to minimize absolute error, so that the training criterion matches the reported metric, worsened 2025 MAE by 0.336 days. The same configuration is the best of the seven on 2024. A change that is sound in principle was decided by which year it was tested on.'),
BULLET('Prequential recalibration as a general remedy. It does what it was designed to do on a drifted year and the opposite on a stable one, significantly worsening both accuracy and month-to-month stability on 2024. It is a treatment that should be applied only when drift has been detected.'),
BULLET('Holding a hyperparameter fixed across arms of a controlled comparison. In the factorial experiment separating encoding from model class, depth was first held equal across all four cells in the belief that this was the fair choice. It was not: depth 8 is reasonable for boosting and severely restrictive for a forest, and the crippled forest arm inverted the result, making encoding and model class appear equally important. Holding depth fixed within each row instead, which is what the contrast requires, gives an encoding main effect of 0.349 days against 0.163 days for model class, and a validity check confirms the forest arm then matches the separately tuned forest to within 0.005 days. The first answer was wrong, and the error was in the experimental design rather than in the code.'));

/* ------------------------------------------------ 9. changes */
add(H1('Changes from the Mid-Semester Report'),
P('The mid-semester report listed four items as remaining. Two were completed, one was completed in part, and one was not. The items are addressed below in the order they were listed.'),
BULLET('Recompute the error within each request type and by agency, and report an interval for each difference: completed, and extended to a decomposition separating request-type composition from a place-specific remainder, with false-discovery-rate control and empirical-Bayes shrinkage.'),
BULLET('Determine whether requests that close at creation belong in the outcome, and treat requests with no close date as right censored: not completed. Requests that close at creation are retained, and the consequences of both decisions are recorded in the preceding section.'),
BULLET('Join American Community Survey neighborhood characteristics, and select model settings on a period extending into the next year: completed in part. The validation period was extended using the 2023 data, and the result is reported above; the conclusion is that extending it does not solve the problem it was proposed to solve. The American Community Survey join was not performed. The correlation between neighborhood characteristics and resolution time was instead computed from characteristics derivable within the 311 data itself, which answers the substance of the question without the external join.'),
BULLET('Compare and contrast with data from another city: completed, using Louisville Metro, together with the controlled follow-up identifying the deadline column as the source of the difference.'),
P('Two statements in the mid-semester materials require correction. The mid-semester report described the modelled data as 957,169 requests, 489,223 from 2024 and 434,299 from 2025; those two figures sum to 923,522, which is the correct modelled count. 957,169 is the count at an earlier stage of the cleaning funnel, before the restriction to closed requests with usable durations and deadlines. Separately, the mid-semester presentation described the two tree models as 0.08 days apart and therefore "near our 0.05-day noise floor." The conclusion that they are indistinguishable is correct, but a standard error is not a decision threshold and 0.08 exceeds 0.05 rather than approaching it. The defensible statement is the interval: 0.079 days, 95 percent interval [-0.018, +0.178], which covers zero.'));

/* ------------------------------------------------ 10. conclusions */
add(H1('Conclusions and Future Work'),
P('Information available when a Baltimore 311 request is filed does predict its resolution time better than the simplest deployable rule, by about 1.5 days of mean absolute error, and the improvement is statistically secure. The factor that matters is narrower than anticipated: the city\'s own deadline, together with what a tree extracts from it within a request type, accounts for nearly all of the gain. Remove it and a random forest performs worse than a per-type median.'),
P('Predictive performance does differ across neighborhoods, and not by chance. After removing the effect of request-type composition, 55 of 206 neighborhoods differ significantly from average, the model is significantly optimistic in 170 of them, and the neighborhoods where it is least accurate are those that already wait longest.'),
P('The project\'s least expected result is about model selection rather than about Baltimore. The ordering of competing models is not stable from year to year, and consequently no validation design built from historical data recovers it. This was established by acquiring a third year of data specifically to test an explanation that had been offered but not examined, and that explanation did not survive the test. The practical implication for work of this kind is that a model ought to be selected for reasons that do not depend on a ranking the data cannot support, such as the stability of its behavior or the interpretability of what it uses.'),
P('Four extensions would materially strengthen the work. A survival analysis treating open requests as right-censored would quantify the selection bias the current filtering introduces, and would matter more for Louisville than for Baltimore. Recomputing the Louisville intervals on a day-block basis would place the external comparison on the same footing as the Baltimore results. Additional years would establish whether the instability reported here is a general feature or a property of 2025 specifically. Finally, since the deadline carries the predictive signal, the more useful operational question may not be how long a request will take but how often and by how much the city\'s own deadline is missed, and where.'));

/* ------------------------------------------------ references */
add(H1('References / Sources'),
BULLET('Open Baltimore. 311 Customer Service Requests, annual datasets for 2023, 2024 and 2025. data.baltimorecity.gov'),
BULLET('Louisville Metro Open Data. Metro 311 Service Requests, 2024 and 2025 layers.'),
BULLET('Benjamini, Y. and Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. Journal of the Royal Statistical Society, Series B, 57(1), 289-300.'),
BULLET('Chen, T. and Guestrin, C. (2016). XGBoost: a scalable tree boosting system. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 785-794.'),
BULLET('Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32.'));

const doc = new Document({
  numbering: {
    config: [{
      reference: 'bullets',
      levels: [{
        level: 0, format: LevelFormat.BULLET, text: '•',
        alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 460, hanging: 260 } } },
      }],
    }],
  },
  styles: {
    default: {
      document: { run: { font: 'Arial', size: 22, color: '000000' } },
      heading1: {
        run: { font: 'Arial', size: 34, bold: true, color: '000000' },
        paragraph: { spacing: { before: 360, after: 160 }, keepNext: true },
      },
      heading2: {
        run: { font: 'Arial', size: 26, bold: true, color: '000000' },
        paragraph: { spacing: { before: 260, after: 120 }, keepNext: true },
      },
    },
  },
  sections: [{
    properties: {
      page: {
        size: { width: 11906, height: 16838 },
        margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 },
      },
    },
    children: body,
  }],
});

Packer.toBuffer(doc).then((b) => {
  fs.writeFileSync(process.argv[2], b);
  console.log('wrote ' + process.argv[2] + '  (' + b.length + ' bytes)');
});

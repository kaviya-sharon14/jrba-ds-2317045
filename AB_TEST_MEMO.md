# A/B Test Decision Memo — Nesavu Handlooms

**To:** Mr. Senthil Kumar  
**From:** Trainee Data Scientist  
**Subject:** August 2025 One-Page Checkout A/B Test Results  

## 1. Question
Did the new one-page checkout (Group B) make more website visitors place an order compared with the old checkout (Group A), and did it increase revenue per visitor?

## 2. Was the test fair and big enough?
Yes. Over 4 weeks in August 2025, 12,018 visitors saw Group A and 11,982 visitors saw Group B. The Sample Ratio Mismatch (SRM) check gave `p = 0.8162`, well above `0.01`, so the 50/50 random split worked properly. Before the test, we calculated that 10,317 users per group were needed to detect a 0.8-point lift from 4.0% conversion (at 80% power and 5% significance). Both groups exceeded that requirement.

## 3. Results

| Metric | Group A (Old) | Group B (New) | Difference / Lift | 95% CI / Test | p-value |
| --- | --- | --- | --- | --- | --- |
| Visitors | 12,018 | 11,982 | 50/50 split | SRM check | 0.8162 |
| Conversion rate | 3.88% | 4.63% | +0.75 points | +0.24 to +1.27 points (`z = 2.896`) | 0.0038 |
| Revenue per user | Rs 78.45 | Rs 81.56 | +Rs 3.11 | Welch t-test | 0.5886 |

The new one-page checkout clearly increased conversion by +0.75 percentage points, and the entire 95% confidence interval (+0.24 to +1.27 points) is above zero. However, revenue per user only rose by Rs 3.11 (`p = 0.5886`), which is not statistically significant and suggests that the extra buyers in Group B spent slightly less per order.

## 4. Segments

| Device | Users A | Users B | Rate A (%) | Rate B (%) | Diff (pts) | Raw p-value | Bonferroni p-value |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Android | 7,137 | 7,089 | 3.43 | 4.70 | +1.26 | 0.0001 | 0.0003 |
| Desktop | 2,981 | 3,022 | 4.46 | 5.29 | +0.83 | 0.1343 | 0.4029 |
| iOS | 1,900 | 1,871 | 4.63 | 3.31 | -1.32 | 0.0384 | 0.1152 |

Android improved strongly (`p_bonferroni = 0.0003`) and Desktop trended upward. iOS dropped by 1.32 points with raw `p = 0.0384`, but because we checked 3 device segments, Bonferroni adjustment gives `p = 0.1152`. We should not treat the iOS drop as a proven failure on its own.

## 5. Recommendation
Adopt the new one-page checkout for all visitors, and do not keep the old checkout for iOS based on this test alone. At the same time, monitor iOS checkout funnel drop-offs and Safari rendering closely over the next month. Track average order value (revenue per order), return rates, and repeat purchases to confirm that higher conversion translates into higher net profit.

## 6. Limits
This test ran for only 4 weeks in August, so seasonal or festival shopping behavior may differ. Splitting into 3 segments increases false-positive risk, which requires Bonferroni correction. The test also assumes no daily "peeking" (stopping early the moment `p < 0.05`) and may include a short-term novelty effect.

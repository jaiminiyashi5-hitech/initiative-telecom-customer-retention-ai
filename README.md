# initiative-telecom-customer-retention-ai

## Part C — Statistical Evidence

### C-1. Hypothesis tests

- **T1:** H0: the mean closed-ticket resolution time is 24 hours; H1: it is not 24 hours. A one-sample t-test is appropriate because one observed mean is compared with one benchmark. We reject H0: the mean is 26.07 hours (`t = 7.30`, `p < 0.001`), so the care promise is not met on average.
- **T2:** H0: weekday and weekend mean resolution times are equal; H1: they differ. A two-sample t-test is appropriate because these are two independent groups. We fail to reject H0 (`t = -1.34`, `p = 0.180`), so the data do not show a weekday/weekend difference.
- **T3:** H0: the mean before-minus-after change for the 30 agents is zero; H1: it is not zero. A paired t-test is appropriate because each agent supplies both measurements. We reject H0 (`t = 4.82`, `p < 0.001`), so the training was associated with a measurable change.
- **T4:** H0: the four metro-city mean resolution times are equal; H1: at least one differs. One-way ANOVA is appropriate because it compares more than two independent means. We reject H0 (`F = 12.38`, `p < 0.001`), so at least one metro city's mean differs.
- **T5:** H0: metro city and channel are independent; H1: the channel mix depends on city. A chi-square test is appropriate because both variables are categorical count data. We reject H0 (`chi-square = 42.39`, `p < 0.001`), so channel mix differs by city.

### C-2. Error-rate trade-off

The measured Type I error rate is 0.0685 with 40 tickets per study and 0.0555 with 160 tickets. At a true mean of 28 hours, power is 0.26 with 40 tickets and 0.8915 with 160 tickets. Moving from 40 to 160 tickets adds 120 tickets to review per study, but raises power by 0.6315.

### C-3. Chart messages

- **City bar:** Audience: care operations managers. Message: Hyderabad's mean is 30.12 hours, the highest among the four metro cities. Bars fit a direct comparison of four means.
- **Resolution histogram:** Audience: care operations and service-design teams. Message: 3,492 closed tickets have a mean of 26.07 hours and a median of 21.9 hours. A histogram fits a distribution and reveals its skew and tail.
- **Correlation heatmap:** Audience: churn-model developers. Message: the matrix shows correlations among 12 numeric feature columns. A heatmap fits a compact comparison of every pair of columns.

### C-4. Outlier trade-off

I would use the IQR 1.5 rule, which sends 160 slow tickets as the default for manual review. The stricter IQR 3.0 rule sends only 34 tickets, missing 126 tickets that the 1.5 rule flags, Whereas the looser IQR 1.0 rule sends 254 tickets, adding 94 reviews but catching more of the long tail. For a parametric/standard-deviation reference, z-score 3 flags 64 tickets (more than 3 standard deviations from the mean), separate from the IQR fence counts.

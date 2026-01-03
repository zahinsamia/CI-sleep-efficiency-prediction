import numpy as np
from scipy.stats import t

# Sample sizes
n_female = len(female_scores)
n_male = len(male_scores)

# Pooled Standard Deviation
sp = np.sqrt(((n_female - 1) * female_std**2 + (n_male - 1) * male_std**2) / (n_female + n_male - 2))

# Test Statistic
t_stat = (female_mean - male_mean) / (sp * np.sqrt(1/n_female + 1/n_male))

# Degrees of Freedom
df = n_female + n_male - 2

# P-value
p_value = 2 * (1 - t.cdf(abs(t_stat), df))

print("T-Statistic: ", t_stat)
print("P-Value: ", p_value)
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("train.csv")

# -------------------------------
# 1. Summary Statistics
# -------------------------------
print(df.describe())

# -------------------------------
# 2. Histograms
# -------------------------------
df.hist(figsize=(10,8))
plt.show()

# -------------------------------
# 3. Boxplot
# -------------------------------
sns.boxplot(x=df['Age'])
plt.show()

# -------------------------------
# 4. Correlation Matrix
# -------------------------------
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.show()

# -------------------------------
# 5. Pairplot
# -------------------------------
sns.pairplot(df[['Survived','Age','Fare','Pclass']])
plt.show()
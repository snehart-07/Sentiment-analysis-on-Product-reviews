import pandas as pd
import matplotlib.pyplot as plt
import csv
from collections import Counter
import re

# Load the dataset
df = pd.read_csv('Reviews.csv/Reviews.csv', engine='python', quoting=csv.QUOTE_MINIMAL, quotechar='"')

# Open a file to write the output
with open('analysis_results.txt', 'w') as f:
    # Basic information
    f.write("Dataset Shape: " + str(df.shape) + "\n")
    f.write("\nColumns: " + str(df.columns.tolist()) + "\n")
    f.write("\nData Types:\n")
    f.write(str(df.dtypes) + "\n")
    f.write("\nMissing Values:\n")
    f.write(str(df.isnull().sum()) + "\n")

    # Descriptive statistics for numerical columns
    f.write("\nDescriptive Statistics:\n")
    f.write(str(df.describe()) + "\n")

    # Score distribution
    f.write("\nScore Distribution:\n")
    f.write(str(df['Score'].value_counts().sort_index()) + "\n")

    # Helpfulness ratio
    df['HelpfulnessRatio'] = df['HelpfulnessNumerator'] / df['HelpfulnessDenominator'].replace(0, 1)  # Avoid division by zero
    f.write("\nHelpfulness Ratio Statistics:\n")
    f.write(str(df['HelpfulnessRatio'].describe()) + "\n")

    # Top 10 most common words in summaries (basic word count)
    summaries = df['Summary'].dropna().str.lower()
    words = []
    for summary in summaries:
        words.extend(re.findall(r'\b\w+\b', summary))

    word_counts = Counter(words)
    f.write("\nTop 10 Most Common Words in Summaries:\n")
    f.write(str(word_counts.most_common(10)) + "\n")

    # Average score by product (top 10 products with most reviews)
    top_products = df['ProductId'].value_counts().head(10).index
    avg_scores = df[df['ProductId'].isin(top_products)].groupby('ProductId')['Score'].mean().sort_values(ascending=False)
    f.write("\nAverage Score for Top 10 Products with Most Reviews:\n")
    f.write(str(avg_scores) + "\n")

# Plot score distribution
plt.figure(figsize=(8, 6))
df['Score'].value_counts().sort_index().plot(kind='bar')
plt.title('Score Distribution')
plt.xlabel('Score')
plt.ylabel('Count')
plt.savefig('score_distribution.png')
print("Analysis complete. Results saved to 'analysis_results.txt' and plot to 'score_distribution.png'")

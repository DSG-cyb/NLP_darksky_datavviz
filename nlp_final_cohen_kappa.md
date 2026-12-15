```python
import pandas as pd
from itertools import combinations
from sklearn.metrics import cohen_kappa_score, confusion_matrix

# ---- EDIT THESE to match your CSV headers ----
files = {"Q7": "NLP_final_proj_joint(Q7).csv",
         "Q8": "NLP_final_proj_joint(Q8).csv"}
RATERS = ["Cale", "JJ", "Yiqing"]
# ----------------------------------------------

labels = ["Biospherism", "Altruism", "Egoism", "Hedonism",
          "Security/Safety", "No Classification Category"]

def load(path):
    df = pd.read_csv(path, encoding="cp1252")
    for c in RATERS:
        df[c] = df[c].astype(str).str.strip()
        df.loc[df[c].str.lower().isin(["", "nan", "blank"]), c] = pd.NA
    return df

def nominal_alpha(ratings):
    coincidences = {}
    marginals = {}
    n_units = 0
    for row in ratings.itertuples(index=False, name=None):
        observed = [value for value in row if pd.notna(value)]
        if len(observed) < 2:
            continue
        counts = pd.Series(observed).value_counts()
        for category_a, count_a in counts.items():
            marginals[category_a] = marginals.get(category_a, 0) + count_a
            for category_b, count_b in counts.items():
                count = count_a * (count_b - (category_a == category_b)) / (len(observed) - 1)
                if count:
                    pair = (category_a, category_b)
                    coincidences[pair] = coincidences.get(pair, 0) + count
        n_units += 1

    total = sum(marginals.values())
    if total < 2:
        return float("nan"), n_units
    observed_disagreement = sum(
        count for (category_a, category_b), count in coincidences.items()
        if category_a != category_b
    ) / total
    expected_disagreement = 1 - sum(
        count * (count - 1) for count in marginals.values()
    ) / (total * (total - 1))
    if expected_disagreement == 0:
        return float("nan"), n_units
    return 1 - observed_disagreement / expected_disagreement, n_units

def report(df, name):
    print(f"\n=== {name} (n={len(df)}) ===")
    alpha, alpha_n = nominal_alpha(df[RATERS])
    print(f"Krippendorff's alpha (nominal, all 3 coders): {alpha:.3f} (n={alpha_n} items with at least 2 ratings)")
    for rater_a, rater_b in combinations(RATERS, 2):
        paired = df.dropna(subset=[rater_a, rater_b])
        a, b = paired[rater_a], paired[rater_b]
        print(f"\n{rater_a} vs {rater_b} (n={len(paired)})")
        print(f"Pairwise Cohen's kappa: {cohen_kappa_score(a, b):.3f}")
        print(f"Agreement: {(a == b).mean()*100:.1f}%")
        cm = confusion_matrix(a, b, labels=labels)
        print(pd.DataFrame(cm, index=labels, columns=labels))
        for t in labels:
            print(f"  {t}: {cohen_kappa_score(a == t, b == t):.3f}")

dfs = {q: load(p) for q, p in files.items()}
for q, df in dfs.items():
    report(df, q)

report(pd.concat(dfs.values(), ignore_index=True), "Q7+Q8 combined")
```

    
    === Q7 (n=352) ===
    Krippendorff's alpha (nominal, all 3 coders): 0.490 (n=333 items with at least 2 ratings)
    
    Cale vs JJ (n=331)
    Pairwise Cohen's kappa: 0.724
    Agreement: 84.0%
                                Biospherism  Altruism  Egoism  Hedonism  \
    Biospherism                           7         0       0         0   
    Altruism                              0        41       2         3   
    Egoism                                1         0      16         0   
    Hedonism                              0         1       0        11   
    Security/Safety                       0         0       0         0   
    No Classification Category            0         2       1         0   
    
                                Security/Safety  No Classification Category  
    Biospherism                               3                           0  
    Altruism                                 20                           0  
    Egoism                                   18                           0  
    Hedonism                                  2                           0  
    Security/Safety                         184                           0  
    No Classification Category                0                          19  
      Biospherism: 0.772
      Altruism: 0.697
      Egoism: 0.560
      Hedonism: 0.776
      Security/Safety: 0.729
      No Classification Category: 0.922
    
    Cale vs Yiqing (n=333)
    Pairwise Cohen's kappa: 0.462
    Agreement: 62.8%
                                Biospherism  Altruism  Egoism  Hedonism  \
    Biospherism                           3         4       0         0   
    Altruism                              1        44       5         2   
    Egoism                                2        13      14         0   
    Hedonism                              0         4       0         6   
    Security/Safety                       2        36       8         1   
    No Classification Category            0         3       0         2   
    
                                Security/Safety  No Classification Category  
    Biospherism                               3                           0  
    Altruism                                  5                           9  
    Egoism                                    3                           4  
    Hedonism                                  1                           3  
    Security/Safety                         124                          13  
    No Classification Category                0                          18  
      Biospherism: 0.315
      Altruism: 0.363
      Egoism: 0.388
      Hedonism: 0.460
      Security/Safety: 0.576
      No Classification Category: 0.465
    
    JJ vs Yiqing (n=331)
    Pairwise Cohen's kappa: 0.336
    Agreement: 55.9%
                                Biospherism  Altruism  Egoism  Hedonism  \
    Biospherism                           3         3       0         0   
    Altruism                              0        25       5         3   
    Egoism                                1         8       7         0   
    Hedonism                              0         6       0         4   
    Security/Safety                       4        59      15         2   
    No Classification Category            0         3       0         2   
    
                                Security/Safety  No Classification Category  
    Biospherism                               1                           1  
    Altruism                                  1                          10  
    Egoism                                    0                           3  
    Hedonism                                  1                           3  
    Security/Safety                         132                          15  
    No Classification Category                0                          14  
      Biospherism: 0.360
      Altruism: 0.186
      Egoism: 0.254
      Hedonism: 0.294
      Security/Safety: 0.446
      No Classification Category: 0.380
    
    === Q8 (n=352) ===
    Krippendorff's alpha (nominal, all 3 coders): 0.640 (n=337 items with at least 2 ratings)
    
    Cale vs JJ (n=335)
    Pairwise Cohen's kappa: 0.778
    Agreement: 81.5%
                                Biospherism  Altruism  Egoism  Hedonism  \
    Biospherism                          52         2       1         4   
    Altruism                              0        41       2         5   
    Egoism                                1         1      46         0   
    Hedonism                              1         3       4        51   
    Security/Safety                       2         2       1         0   
    No Classification Category            2        10       9         1   
    
                                Security/Safety  No Classification Category  
    Biospherism                               2                           0  
    Altruism                                  2                           0  
    Egoism                                    1                           1  
    Hedonism                                  1                           1  
    Security/Safety                          47                           0  
    No Classification Category                3                          36  
      Biospherism: 0.847
      Altruism: 0.705
      Egoism: 0.777
      Hedonism: 0.800
      Security/Safety: 0.846
      No Classification Category: 0.683
    
    Cale vs Yiqing (n=337)
    Pairwise Cohen's kappa: 0.572
    Agreement: 64.4%
                                Biospherism  Altruism  Egoism  Hedonism  \
    Biospherism                          46        10       1         2   
    Altruism                              0        32       3         7   
    Egoism                                3        21      12         1   
    Hedonism                              1         6       3        49   
    Security/Safety                       0        13       1         0   
    No Classification Category            1        13       2         1   
    
                                Security/Safety  No Classification Category  
    Biospherism                               2                           0  
    Altruism                                  0                           9  
    Egoism                                    1                          12  
    Hedonism                                  0                           2  
    Security/Safety                          33                           5  
    No Classification Category                0                          45  
      Biospherism: 0.786
      Altruism: 0.301
      Egoism: 0.267
      Hedonism: 0.768
      Security/Safety: 0.714
      No Classification Category: 0.584
    
    JJ vs Yiqing (n=335)
    Pairwise Cohen's kappa: 0.576
    Agreement: 64.5%
                                Biospherism  Altruism  Egoism  Hedonism  \
    Biospherism                          44        12       0         1   
    Altruism                              0        39       1         6   
    Egoism                                4        27      15         3   
    Hedonism                              3         7       3        46   
    Security/Safety                       0        10       2         2   
    No Classification Category            0         0       1         1   
    
                                Security/Safety  No Classification Category  
    Biospherism                               0                           1  
    Altruism                                  0                          13  
    Egoism                                    0                          14  
    Hedonism                                  0                           2  
    Security/Safety                          36                           6  
    No Classification Category                0                          36  
      Biospherism: 0.770
      Altruism: 0.369
      Egoism: 0.283
      Hedonism: 0.716
      Security/Safety: 0.750
      No Classification Category: 0.594
    
    === Q7+Q8 combined (n=704) ===
    Krippendorff's alpha (nominal, all 3 coders): 0.604 (n=670 items with at least 2 ratings)
    
    Cale vs JJ (n=666)
    Pairwise Cohen's kappa: 0.777
    Agreement: 82.7%
                                Biospherism  Altruism  Egoism  Hedonism  \
    Biospherism                          59         2       1         4   
    Altruism                              0        82       4         8   
    Egoism                                2         1      62         0   
    Hedonism                              1         4       4        62   
    Security/Safety                       2         2       1         0   
    No Classification Category            2        12      10         1   
    
                                Security/Safety  No Classification Category  
    Biospherism                               5                           0  
    Altruism                                 22                           0  
    Egoism                                   19                           1  
    Hedonism                                  3                           1  
    Security/Safety                         231                           0  
    No Classification Category                3                          55  
      Biospherism: 0.845
      Altruism: 0.700
      Egoism: 0.706
      Hedonism: 0.805
      Security/Safety: 0.821
      No Classification Category: 0.762
    
    Cale vs Yiqing (n=670)
    Pairwise Cohen's kappa: 0.547
    Agreement: 63.6%
                                Biospherism  Altruism  Egoism  Hedonism  \
    Biospherism                          49        14       1         2   
    Altruism                              1        76       8         9   
    Egoism                                5        34      26         1   
    Hedonism                              1        10       3        55   
    Security/Safety                       2        49       9         1   
    No Classification Category            1        16       2         3   
    
                                Security/Safety  No Classification Category  
    Biospherism                               5                           0  
    Altruism                                  5                          18  
    Egoism                                    4                          16  
    Hedonism                                  1                           5  
    Security/Safety                         157                          18  
    No Classification Category                0                          63  
      Biospherism: 0.728
      Altruism: 0.335
      Egoism: 0.322
      Hedonism: 0.723
      Security/Safety: 0.672
      No Classification Category: 0.547
    
    JJ vs Yiqing (n=666)
    Pairwise Cohen's kappa: 0.503
    Agreement: 60.2%
                                Biospherism  Altruism  Egoism  Hedonism  \
    Biospherism                          47        15       0         1   
    Altruism                              0        64       6         9   
    Egoism                                5        35      22         3   
    Hedonism                              3        13       3        50   
    Security/Safety                       4        69      17         4   
    No Classification Category            0         3       1         3   
    
                                Security/Safety  No Classification Category  
    Biospherism                               1                           2  
    Altruism                                  1                          23  
    Egoism                                    0                          17  
    Hedonism                                  1                           5  
    Security/Safety                         168                          21  
    No Classification Category                0                          50  
      Biospherism: 0.726
      Altruism: 0.276
      Egoism: 0.269
      Hedonism: 0.652
      Security/Safety: 0.618
      No Classification Category: 0.516



```python
%matplotlib inline
import pandas as pd
import matplotlib.pyplot as plt

files = {"Q7": "NLP_final_proj_joint(Q7).csv",
         "Q8": "NLP_final_proj_joint(Q8).csv"}
raters = ["Cale", "JJ", "Yiqing"]
labels = ["Biospherism", "Altruism", "Egoism", "Hedonism",
          "Security/Safety", "No Classification Category"]

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharex=True)
bar_height = 0.24
positions = list(range(len(labels)))
colors = {"Cale": "#E58B3A", "JJ": "#3568A8", "Yiqing": "#2A9D8F"}

data_by_question = {}
for question, csv_path in files.items():
    d = pd.read_csv(csv_path, encoding="cp1252")
    for column in raters:
        d[column] = d[column].astype("string").str.strip()
        d.loc[d[column].str.lower().isin(["", "nan", "blank"]), column] = pd.NA
    data_by_question[question] = d

max_count = max(
    d[column].value_counts().reindex(labels, fill_value=0).max()
    for d in data_by_question.values() for column in raters
)
x_limit = max_count * 1.18

for ax, (question, d) in zip(axes, data_by_question.items()):
    offset = len(raters) * bar_height / 2
    rater_bars = {}
    for rater_index, rater in enumerate(raters):
        counts = d[rater].value_counts().reindex(labels, fill_value=0)
        bar_positions = [p + (rater_index * bar_height) - offset
                         for p in positions]
        rater_bars[rater] = ax.barh(bar_positions, counts, bar_height,
                                    label=rater, color=colors[rater], zorder=3)
        ax.bar_label(rater_bars[rater], padding=2, fontsize=8, color="#333333")
    ax.set_yticks(positions, labels)
    ax.set_title(question, fontsize=15, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle=":", linewidth=0.8, alpha=0.65, zorder=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, x_limit)
    ax.spines[["top", "right", "left"]].set_visible(False)

for ax in axes:
    ax.invert_yaxis()
fig.legend(handles=list(rater_bars.values()), labels=raters,
           loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.94))
fig.suptitle("Responses by Thematic Category", fontsize=19, fontweight="bold", y=1.02)
fig.supxlabel("Number of responses", fontsize=11, y=0.02)
plt.tight_layout(rect=[0, 0.04, 1, 0.88], w_pad=3)
plt.savefig("q7_q8_category_totals.png", dpi=200, bbox_inches="tight")
plt.show()

```


    
![png](nlp_final_cohen_kappa_files/nlp_final_cohen_kappa_1_0.png)
    



```python
import pandas as pd
import matplotlib.pyplot as plt
from itertools import combinations
from sklearn.metrics import confusion_matrix

files = {"Q7": "NLP_final_proj_joint(Q7).csv",
         "Q8": "NLP_final_proj_joint(Q8).csv"}
raters = ["Cale", "JJ", "Yiqing"]
labels = ["Biospherism", "Altruism", "Egoism", "Hedonism",
          "Security/Safety", "No Classification Category"]

combined = []
for csv_path in files.values():
    d = pd.read_csv(csv_path, encoding="cp1252")
    for column in raters:
        d[column] = d[column].astype("string").str.strip()
        d.loc[d[column].str.lower().isin(["", "nan", "blank"]), column] = pd.NA
    combined.append(d)

data = pd.concat(combined, ignore_index=True)
plt.style.use("seaborn-v0_8-white")
fig, axes = plt.subplots(1, 3, figsize=(20, 7), constrained_layout=True)

pairs = list(combinations(raters, 2))
for ax, (rater_a, rater_b) in zip(axes, pairs):
    paired = data.dropna(subset=[rater_a, rater_b])
    counts = confusion_matrix(paired[rater_a], paired[rater_b], labels=labels)
    row_totals = counts.sum(axis=1, keepdims=True)
    row_percent = counts / row_totals * 100

    image = ax.imshow(row_percent, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel(f"{rater_b} response", fontweight="bold", labelpad=10)
    ax.set_ylabel(f"{rater_a} response", fontweight="bold", labelpad=10)
    ax.set_title(f"{rater_a} vs {rater_b} (n={len(paired)})",
                 fontsize=14, fontweight="bold", pad=16)
    for row in range(len(labels)):
        for col in range(len(labels)):
            value = row_percent[row, col]
            ax.text(col, row, f"{value:.1f}%", ha="center", va="center",
                    color="white" if value >= 50 else "#20242a",
                    fontsize=8, fontweight="bold" if row == col else "normal")
    ax.set_xticks([x - 0.5 for x in range(1, len(labels))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(labels))], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

fig.colorbar(image, ax=axes, fraction=0.02, pad=0.02,
             label="Percent of row-rater responses")
fig.suptitle("Pairwise percent agreement: Combined Q7 + Q8",
             fontsize=20, fontweight="bold")
fig.savefig("q7_q8_combined_confusion_matrices.png", dpi=250, bbox_inches="tight")
plt.show()

```


    
![png](nlp_final_cohen_kappa_files/nlp_final_cohen_kappa_2_0.png)
    



```python
import pandas as pd
import itertools
from sklearn.metrics import cohen_kappa_score

files = {"Q7": "NLP_final_proj_joint(Q7).csv",
         "Q8": "NLP_final_proj_joint(Q8).csv"}
raters = ["Cale", "JJ", "Yiqing"]
labels = ["Biospherism", "Altruism", "Egoism", "Hedonism",
          "Security/Safety", "No Classification Category"]

frames = []
for question, csv_path in files.items():
    d = pd.read_csv(csv_path, encoding="cp1252")
    d["Question"] = question
    for rater in raters:
        d[rater] = d[rater].astype("string").str.strip()
        d.loc[d[rater].str.lower().isin(["", "nan", "blank"]), rater] = pd.NA
    frames.append(d)

data = pd.concat(frames, ignore_index=True)
rows = []

for label in labels:
    row = {"Thematic code": label}
    binary_ratings = data[raters].apply(
        lambda column: column.map(lambda value: pd.NA if pd.isna(value) else value == label)
    )
    alpha, alpha_n = nominal_alpha(binary_ratings)
    row["Krippendorff alpha (binary nominal)"] = round(alpha, 3)
    row["Alpha n items"] = alpha_n

    for rater in raters:
        row[f"{rater} count"] = int((data[rater] == label).sum())

    paired = data.dropna(subset=raters)
    row["Full agreement n"] = int(((paired[raters[0]] == label) &
                                   (paired[raters[1]] == label) &
                                   (paired[raters[2]] == label)).sum())

    all_three_agree = (paired[raters].eq(label).sum(axis=1) == 3)
    row["All three agree %"] = round(all_three_agree.mean() * 100, 1) if len(paired) else 0.0

    for rater_a, rater_b in itertools.combinations(raters, 2):
        pair = data.dropna(subset=[rater_a, rater_b])
        agreement = ((pair[rater_a] == label) & (pair[rater_b] == label)).mean()
        row[f"{rater_a}-{rater_b} agreement %"] = round(agreement * 100, 1)
        row[f"{rater_a}-{rater_b} kappa"] = round(
            cohen_kappa_score(pair[rater_a] == label, pair[rater_b] == label), 3
        )

    rows.append(row)

agreement_by_code = pd.DataFrame(rows)
agreement_by_code

```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Thematic code</th>
      <th>Krippendorff alpha (binary nominal)</th>
      <th>Alpha n items</th>
      <th>Cale count</th>
      <th>JJ count</th>
      <th>Yiqing count</th>
      <th>Full agreement n</th>
      <th>All three agree %</th>
      <th>Cale-JJ agreement %</th>
      <th>Cale-JJ kappa</th>
      <th>Cale-Yiqing agreement %</th>
      <th>Cale-Yiqing kappa</th>
      <th>JJ-Yiqing agreement %</th>
      <th>JJ-Yiqing kappa</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Biospherism</td>
      <td>0.768</td>
      <td>670</td>
      <td>71</td>
      <td>66</td>
      <td>59</td>
      <td>47</td>
      <td>7.1</td>
      <td>8.9</td>
      <td>0.845</td>
      <td>7.3</td>
      <td>0.728</td>
      <td>7.1</td>
      <td>0.726</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Altruism</td>
      <td>0.406</td>
      <td>670</td>
      <td>117</td>
      <td>103</td>
      <td>199</td>
      <td>52</td>
      <td>7.8</td>
      <td>12.3</td>
      <td>0.700</td>
      <td>11.3</td>
      <td>0.335</td>
      <td>9.6</td>
      <td>0.276</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Egoism</td>
      <td>0.447</td>
      <td>670</td>
      <td>86</td>
      <td>82</td>
      <td>49</td>
      <td>19</td>
      <td>2.9</td>
      <td>9.3</td>
      <td>0.706</td>
      <td>3.9</td>
      <td>0.322</td>
      <td>3.3</td>
      <td>0.269</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Hedonism</td>
      <td>0.726</td>
      <td>670</td>
      <td>75</td>
      <td>75</td>
      <td>71</td>
      <td>47</td>
      <td>7.1</td>
      <td>9.3</td>
      <td>0.805</td>
      <td>8.2</td>
      <td>0.723</td>
      <td>7.5</td>
      <td>0.652</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Security/Safety</td>
      <td>0.702</td>
      <td>670</td>
      <td>236</td>
      <td>283</td>
      <td>172</td>
      <td>157</td>
      <td>23.6</td>
      <td>34.7</td>
      <td>0.821</td>
      <td>23.4</td>
      <td>0.672</td>
      <td>25.2</td>
      <td>0.618</td>
    </tr>
    <tr>
      <th>5</th>
      <td>No Classification Category</td>
      <td>0.596</td>
      <td>670</td>
      <td>85</td>
      <td>57</td>
      <td>121</td>
      <td>49</td>
      <td>7.4</td>
      <td>8.3</td>
      <td>0.762</td>
      <td>9.4</td>
      <td>0.547</td>
      <td>7.5</td>
      <td>0.516</td>
    </tr>
  </tbody>
</table>
</div>




```python
import pandas as pd
from itertools import combinations
from sklearn.metrics import cohen_kappa_score

raters = ["Cale", "JJ", "Yiqing"]
workbooks = {
    "Q7": {"path": "Q7_human_vs_persona_codes.xlsx", "sheet": "Q7",
          "persona_columns": {"Cale": "persona_cale", "JJ": "persona_jj",
                              "Yiqing": "persona_Yiqing"}},
    "Q8": {"path": "Q8_human_vs_persona_codes.xlsx", "sheet": "Q8",
          "persona_columns": {"Cale": "persona_cale", "JJ": "persona_jj",
                              "Yiqing": "persona_Yiqing"}},
}
labels = ["Biospherism", "Altruism", "Egoism", "Hedonism",
          "Security/Safety", "No Classification Category"]

for question, workbook in workbooks.items():
    ratings = pd.read_excel(workbook["path"], sheet_name=workbook["sheet"])
    persona_pairs = [(rater, workbook["persona_columns"][rater]) for rater in raters]
    comparison_pairs = list(combinations(raters, 2)) + persona_pairs

    for column in set(sum(([a, b] for a, b in comparison_pairs), [])):
        ratings[column] = ratings[column].astype("string").str.strip()
        ratings.loc[ratings[column].str.lower().isin(["", "nan", "blank"]), column] = pd.NA

    summary_rows = []
    theme_rows = []
    for column_a, column_b in comparison_pairs:
        paired = ratings.dropna(subset=[column_a, column_b])
        comparison = f"{column_a} vs {column_b}"
        summary_rows.append({
            "Comparison": comparison,
            "N paired items": len(paired),
            "Exact agreement %": round((paired[column_a] == paired[column_b]).mean() * 100, 1),
            "Cohen's kappa": round(cohen_kappa_score(paired[column_a], paired[column_b]), 3),
        })

        for label in labels:
            a_is_label = paired[column_a] == label
            b_is_label = paired[column_b] == label
            theme_rows.append({
                "Comparison": comparison,
                "Thematic code": label,
                "N paired items": len(paired),
                "Theme yes/no agreement %": round((a_is_label == b_is_label).mean() * 100, 1),
                "Both assigned code n": int((a_is_label & b_is_label).sum()),
                "Both assigned code %": round((a_is_label & b_is_label).mean() * 100, 1),
            })

    pairwise_xlsx_summary = pd.DataFrame(summary_rows)
    thematic_xlsx_agreement = pd.DataFrame(theme_rows)
    pairwise_xlsx_summary.to_csv(f"{question}_pairwise_agreement.csv", index=False)
    thematic_xlsx_agreement.to_csv(f"{question}_thematic_agreement.csv", index=False)
    print(f"{question}: pairwise agreement and Cohen's kappa")
    display(pairwise_xlsx_summary)
    print("Per-theme agreement: yes/no agreement tests whether both coders assign the code; both-assigned % shows the share of paired items where both selected that code.")
    display(thematic_xlsx_agreement)

```

    Q7: pairwise agreement and Cohen's kappa



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Comparison</th>
      <th>N paired items</th>
      <th>Exact agreement %</th>
      <th>Cohen's kappa</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Cale vs JJ</td>
      <td>331</td>
      <td>84.3</td>
      <td>0.728</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Cale vs Yiqing</td>
      <td>333</td>
      <td>62.8</td>
      <td>0.461</td>
    </tr>
    <tr>
      <th>2</th>
      <td>JJ vs Yiqing</td>
      <td>331</td>
      <td>55.9</td>
      <td>0.336</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Cale vs persona_cale</td>
      <td>332</td>
      <td>69.9</td>
      <td>0.516</td>
    </tr>
    <tr>
      <th>4</th>
      <td>JJ vs persona_jj</td>
      <td>330</td>
      <td>68.8</td>
      <td>0.445</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Yiqing vs persona_Yiqing</td>
      <td>332</td>
      <td>52.1</td>
      <td>0.316</td>
    </tr>
  </tbody>
</table>
</div>


    Per-theme agreement: yes/no agreement tests whether both coders assign the code; both-assigned % shows the share of paired items where both selected that code.



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Comparison</th>
      <th>Thematic code</th>
      <th>N paired items</th>
      <th>Theme yes/no agreement %</th>
      <th>Both assigned code n</th>
      <th>Both assigned code %</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Cale vs JJ</td>
      <td>Biospherism</td>
      <td>331</td>
      <td>99.1</td>
      <td>7</td>
      <td>2.1</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Cale vs JJ</td>
      <td>Altruism</td>
      <td>331</td>
      <td>91.5</td>
      <td>41</td>
      <td>12.4</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Cale vs JJ</td>
      <td>Egoism</td>
      <td>331</td>
      <td>93.4</td>
      <td>16</td>
      <td>4.8</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Cale vs JJ</td>
      <td>Hedonism</td>
      <td>331</td>
      <td>98.2</td>
      <td>11</td>
      <td>3.3</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Cale vs JJ</td>
      <td>Security/Safety</td>
      <td>331</td>
      <td>87.3</td>
      <td>185</td>
      <td>55.9</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Cale vs JJ</td>
      <td>No Classification Category</td>
      <td>331</td>
      <td>99.1</td>
      <td>19</td>
      <td>5.7</td>
    </tr>
    <tr>
      <th>6</th>
      <td>Cale vs Yiqing</td>
      <td>Biospherism</td>
      <td>333</td>
      <td>96.7</td>
      <td>3</td>
      <td>0.9</td>
    </tr>
    <tr>
      <th>7</th>
      <td>Cale vs Yiqing</td>
      <td>Altruism</td>
      <td>333</td>
      <td>75.4</td>
      <td>44</td>
      <td>13.2</td>
    </tr>
    <tr>
      <th>8</th>
      <td>Cale vs Yiqing</td>
      <td>Egoism</td>
      <td>333</td>
      <td>89.5</td>
      <td>14</td>
      <td>4.2</td>
    </tr>
    <tr>
      <th>9</th>
      <td>Cale vs Yiqing</td>
      <td>Hedonism</td>
      <td>333</td>
      <td>96.1</td>
      <td>6</td>
      <td>1.8</td>
    </tr>
    <tr>
      <th>10</th>
      <td>Cale vs Yiqing</td>
      <td>Security/Safety</td>
      <td>333</td>
      <td>78.1</td>
      <td>124</td>
      <td>37.2</td>
    </tr>
    <tr>
      <th>11</th>
      <td>Cale vs Yiqing</td>
      <td>No Classification Category</td>
      <td>333</td>
      <td>89.8</td>
      <td>18</td>
      <td>5.4</td>
    </tr>
    <tr>
      <th>12</th>
      <td>JJ vs Yiqing</td>
      <td>Biospherism</td>
      <td>331</td>
      <td>97.0</td>
      <td>3</td>
      <td>0.9</td>
    </tr>
    <tr>
      <th>13</th>
      <td>JJ vs Yiqing</td>
      <td>Altruism</td>
      <td>331</td>
      <td>70.4</td>
      <td>25</td>
      <td>7.6</td>
    </tr>
    <tr>
      <th>14</th>
      <td>JJ vs Yiqing</td>
      <td>Egoism</td>
      <td>331</td>
      <td>90.3</td>
      <td>7</td>
      <td>2.1</td>
    </tr>
    <tr>
      <th>15</th>
      <td>JJ vs Yiqing</td>
      <td>Hedonism</td>
      <td>331</td>
      <td>94.9</td>
      <td>4</td>
      <td>1.2</td>
    </tr>
    <tr>
      <th>16</th>
      <td>JJ vs Yiqing</td>
      <td>Security/Safety</td>
      <td>331</td>
      <td>70.4</td>
      <td>132</td>
      <td>39.9</td>
    </tr>
    <tr>
      <th>17</th>
      <td>JJ vs Yiqing</td>
      <td>No Classification Category</td>
      <td>331</td>
      <td>88.8</td>
      <td>14</td>
      <td>4.2</td>
    </tr>
    <tr>
      <th>18</th>
      <td>Cale vs persona_cale</td>
      <td>Biospherism</td>
      <td>332</td>
      <td>94.3</td>
      <td>9</td>
      <td>2.7</td>
    </tr>
    <tr>
      <th>19</th>
      <td>Cale vs persona_cale</td>
      <td>Altruism</td>
      <td>332</td>
      <td>85.8</td>
      <td>27</td>
      <td>8.1</td>
    </tr>
    <tr>
      <th>20</th>
      <td>Cale vs persona_cale</td>
      <td>Egoism</td>
      <td>332</td>
      <td>87.7</td>
      <td>16</td>
      <td>4.8</td>
    </tr>
    <tr>
      <th>21</th>
      <td>Cale vs persona_cale</td>
      <td>Hedonism</td>
      <td>332</td>
      <td>95.2</td>
      <td>4</td>
      <td>1.2</td>
    </tr>
    <tr>
      <th>22</th>
      <td>Cale vs persona_cale</td>
      <td>Security/Safety</td>
      <td>332</td>
      <td>83.1</td>
      <td>165</td>
      <td>49.7</td>
    </tr>
    <tr>
      <th>23</th>
      <td>Cale vs persona_cale</td>
      <td>No Classification Category</td>
      <td>332</td>
      <td>93.7</td>
      <td>11</td>
      <td>3.3</td>
    </tr>
    <tr>
      <th>24</th>
      <td>JJ vs persona_jj</td>
      <td>Biospherism</td>
      <td>330</td>
      <td>94.5</td>
      <td>7</td>
      <td>2.1</td>
    </tr>
    <tr>
      <th>25</th>
      <td>JJ vs persona_jj</td>
      <td>Altruism</td>
      <td>330</td>
      <td>83.3</td>
      <td>18</td>
      <td>5.5</td>
    </tr>
    <tr>
      <th>26</th>
      <td>JJ vs persona_jj</td>
      <td>Egoism</td>
      <td>330</td>
      <td>90.3</td>
      <td>14</td>
      <td>4.2</td>
    </tr>
    <tr>
      <th>27</th>
      <td>JJ vs persona_jj</td>
      <td>Hedonism</td>
      <td>330</td>
      <td>94.2</td>
      <td>3</td>
      <td>0.9</td>
    </tr>
    <tr>
      <th>28</th>
      <td>JJ vs persona_jj</td>
      <td>Security/Safety</td>
      <td>330</td>
      <td>81.2</td>
      <td>180</td>
      <td>54.5</td>
    </tr>
    <tr>
      <th>29</th>
      <td>JJ vs persona_jj</td>
      <td>No Classification Category</td>
      <td>330</td>
      <td>93.9</td>
      <td>5</td>
      <td>1.5</td>
    </tr>
    <tr>
      <th>30</th>
      <td>Yiqing vs persona_Yiqing</td>
      <td>Biospherism</td>
      <td>332</td>
      <td>94.9</td>
      <td>3</td>
      <td>0.9</td>
    </tr>
    <tr>
      <th>31</th>
      <td>Yiqing vs persona_Yiqing</td>
      <td>Altruism</td>
      <td>332</td>
      <td>72.3</td>
      <td>25</td>
      <td>7.5</td>
    </tr>
    <tr>
      <th>32</th>
      <td>Yiqing vs persona_Yiqing</td>
      <td>Egoism</td>
      <td>332</td>
      <td>81.6</td>
      <td>12</td>
      <td>3.6</td>
    </tr>
    <tr>
      <th>33</th>
      <td>Yiqing vs persona_Yiqing</td>
      <td>Hedonism</td>
      <td>332</td>
      <td>95.8</td>
      <td>4</td>
      <td>1.2</td>
    </tr>
    <tr>
      <th>34</th>
      <td>Yiqing vs persona_Yiqing</td>
      <td>Security/Safety</td>
      <td>332</td>
      <td>70.8</td>
      <td>118</td>
      <td>35.5</td>
    </tr>
    <tr>
      <th>35</th>
      <td>Yiqing vs persona_Yiqing</td>
      <td>No Classification Category</td>
      <td>332</td>
      <td>88.9</td>
      <td>11</td>
      <td>3.3</td>
    </tr>
  </tbody>
</table>
</div>


    Q8: pairwise agreement and Cohen's kappa



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Comparison</th>
      <th>N paired items</th>
      <th>Exact agreement %</th>
      <th>Cohen's kappa</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Cale vs JJ</td>
      <td>335</td>
      <td>81.5</td>
      <td>0.778</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Cale vs Yiqing</td>
      <td>337</td>
      <td>64.4</td>
      <td>0.572</td>
    </tr>
    <tr>
      <th>2</th>
      <td>JJ vs Yiqing</td>
      <td>335</td>
      <td>64.5</td>
      <td>0.576</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Cale vs persona_cale</td>
      <td>337</td>
      <td>68.0</td>
      <td>0.614</td>
    </tr>
    <tr>
      <th>4</th>
      <td>JJ vs persona_jj</td>
      <td>335</td>
      <td>69.6</td>
      <td>0.632</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Yiqing vs persona_Yiqing</td>
      <td>337</td>
      <td>57.3</td>
      <td>0.499</td>
    </tr>
  </tbody>
</table>
</div>


    Per-theme agreement: yes/no agreement tests whether both coders assign the code; both-assigned % shows the share of paired items where both selected that code.



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Comparison</th>
      <th>Thematic code</th>
      <th>N paired items</th>
      <th>Theme yes/no agreement %</th>
      <th>Both assigned code n</th>
      <th>Both assigned code %</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Cale vs JJ</td>
      <td>Biospherism</td>
      <td>335</td>
      <td>95.5</td>
      <td>52</td>
      <td>15.5</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Cale vs JJ</td>
      <td>Altruism</td>
      <td>335</td>
      <td>91.9</td>
      <td>41</td>
      <td>12.2</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Cale vs JJ</td>
      <td>Egoism</td>
      <td>335</td>
      <td>93.7</td>
      <td>46</td>
      <td>13.7</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Cale vs JJ</td>
      <td>Hedonism</td>
      <td>335</td>
      <td>94.0</td>
      <td>51</td>
      <td>15.2</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Cale vs JJ</td>
      <td>Security/Safety</td>
      <td>335</td>
      <td>95.8</td>
      <td>47</td>
      <td>14.0</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Cale vs JJ</td>
      <td>No Classification Category</td>
      <td>335</td>
      <td>91.9</td>
      <td>36</td>
      <td>10.7</td>
    </tr>
    <tr>
      <th>6</th>
      <td>Cale vs Yiqing</td>
      <td>Biospherism</td>
      <td>337</td>
      <td>94.1</td>
      <td>46</td>
      <td>13.6</td>
    </tr>
    <tr>
      <th>7</th>
      <td>Cale vs Yiqing</td>
      <td>Altruism</td>
      <td>337</td>
      <td>75.7</td>
      <td>32</td>
      <td>9.5</td>
    </tr>
    <tr>
      <th>8</th>
      <td>Cale vs Yiqing</td>
      <td>Egoism</td>
      <td>337</td>
      <td>85.8</td>
      <td>12</td>
      <td>3.6</td>
    </tr>
    <tr>
      <th>9</th>
      <td>Cale vs Yiqing</td>
      <td>Hedonism</td>
      <td>337</td>
      <td>93.2</td>
      <td>49</td>
      <td>14.5</td>
    </tr>
    <tr>
      <th>10</th>
      <td>Cale vs Yiqing</td>
      <td>Security/Safety</td>
      <td>337</td>
      <td>93.5</td>
      <td>33</td>
      <td>9.8</td>
    </tr>
    <tr>
      <th>11</th>
      <td>Cale vs Yiqing</td>
      <td>No Classification Category</td>
      <td>337</td>
      <td>86.6</td>
      <td>45</td>
      <td>13.4</td>
    </tr>
    <tr>
      <th>12</th>
      <td>JJ vs Yiqing</td>
      <td>Biospherism</td>
      <td>335</td>
      <td>93.7</td>
      <td>44</td>
      <td>13.1</td>
    </tr>
    <tr>
      <th>13</th>
      <td>JJ vs Yiqing</td>
      <td>Altruism</td>
      <td>335</td>
      <td>77.3</td>
      <td>39</td>
      <td>11.6</td>
    </tr>
    <tr>
      <th>14</th>
      <td>JJ vs Yiqing</td>
      <td>Egoism</td>
      <td>335</td>
      <td>83.6</td>
      <td>15</td>
      <td>4.5</td>
    </tr>
    <tr>
      <th>15</th>
      <td>JJ vs Yiqing</td>
      <td>Hedonism</td>
      <td>335</td>
      <td>91.6</td>
      <td>46</td>
      <td>13.7</td>
    </tr>
    <tr>
      <th>16</th>
      <td>JJ vs Yiqing</td>
      <td>Security/Safety</td>
      <td>335</td>
      <td>94.0</td>
      <td>36</td>
      <td>10.7</td>
    </tr>
    <tr>
      <th>17</th>
      <td>JJ vs Yiqing</td>
      <td>No Classification Category</td>
      <td>335</td>
      <td>88.7</td>
      <td>36</td>
      <td>10.7</td>
    </tr>
    <tr>
      <th>18</th>
      <td>Cale vs persona_cale</td>
      <td>Biospherism</td>
      <td>337</td>
      <td>92.9</td>
      <td>56</td>
      <td>16.6</td>
    </tr>
    <tr>
      <th>19</th>
      <td>Cale vs persona_cale</td>
      <td>Altruism</td>
      <td>337</td>
      <td>86.9</td>
      <td>16</td>
      <td>4.7</td>
    </tr>
    <tr>
      <th>20</th>
      <td>Cale vs persona_cale</td>
      <td>Egoism</td>
      <td>337</td>
      <td>86.6</td>
      <td>32</td>
      <td>9.5</td>
    </tr>
    <tr>
      <th>21</th>
      <td>Cale vs persona_cale</td>
      <td>Hedonism</td>
      <td>337</td>
      <td>91.7</td>
      <td>50</td>
      <td>14.8</td>
    </tr>
    <tr>
      <th>22</th>
      <td>Cale vs persona_cale</td>
      <td>Security/Safety</td>
      <td>337</td>
      <td>90.5</td>
      <td>40</td>
      <td>11.9</td>
    </tr>
    <tr>
      <th>23</th>
      <td>Cale vs persona_cale</td>
      <td>No Classification Category</td>
      <td>337</td>
      <td>87.2</td>
      <td>35</td>
      <td>10.4</td>
    </tr>
    <tr>
      <th>24</th>
      <td>JJ vs persona_jj</td>
      <td>Biospherism</td>
      <td>335</td>
      <td>92.5</td>
      <td>53</td>
      <td>15.8</td>
    </tr>
    <tr>
      <th>25</th>
      <td>JJ vs persona_jj</td>
      <td>Altruism</td>
      <td>335</td>
      <td>88.7</td>
      <td>34</td>
      <td>10.1</td>
    </tr>
    <tr>
      <th>26</th>
      <td>JJ vs persona_jj</td>
      <td>Egoism</td>
      <td>335</td>
      <td>85.7</td>
      <td>37</td>
      <td>11.0</td>
    </tr>
    <tr>
      <th>27</th>
      <td>JJ vs persona_jj</td>
      <td>Hedonism</td>
      <td>335</td>
      <td>90.7</td>
      <td>46</td>
      <td>13.7</td>
    </tr>
    <tr>
      <th>28</th>
      <td>JJ vs persona_jj</td>
      <td>Security/Safety</td>
      <td>335</td>
      <td>90.7</td>
      <td>45</td>
      <td>13.4</td>
    </tr>
    <tr>
      <th>29</th>
      <td>JJ vs persona_jj</td>
      <td>No Classification Category</td>
      <td>335</td>
      <td>90.7</td>
      <td>18</td>
      <td>5.4</td>
    </tr>
    <tr>
      <th>30</th>
      <td>Yiqing vs persona_Yiqing</td>
      <td>Biospherism</td>
      <td>337</td>
      <td>90.2</td>
      <td>47</td>
      <td>13.9</td>
    </tr>
    <tr>
      <th>31</th>
      <td>Yiqing vs persona_Yiqing</td>
      <td>Altruism</td>
      <td>337</td>
      <td>75.1</td>
      <td>23</td>
      <td>6.8</td>
    </tr>
    <tr>
      <th>32</th>
      <td>Yiqing vs persona_Yiqing</td>
      <td>Egoism</td>
      <td>337</td>
      <td>80.1</td>
      <td>18</td>
      <td>5.3</td>
    </tr>
    <tr>
      <th>33</th>
      <td>Yiqing vs persona_Yiqing</td>
      <td>Hedonism</td>
      <td>337</td>
      <td>91.7</td>
      <td>45</td>
      <td>13.4</td>
    </tr>
    <tr>
      <th>34</th>
      <td>Yiqing vs persona_Yiqing</td>
      <td>Security/Safety</td>
      <td>337</td>
      <td>91.1</td>
      <td>31</td>
      <td>9.2</td>
    </tr>
    <tr>
      <th>35</th>
      <td>Yiqing vs persona_Yiqing</td>
      <td>No Classification Category</td>
      <td>337</td>
      <td>86.4</td>
      <td>29</td>
      <td>8.6</td>
    </tr>
  </tbody>
</table>
</div>


## Combined Q7 + Q8: Who Does Each Persona Match?

Each panel is one persona. Its three dots show the percentage of exact thematic-code matches with Cale, JJ, and Yiqing. The dot for the person the persona was created for is highlighted in that person's color; the other two comparisons are gray. All three comparisons for a persona use the same complete responses. This shows similarity to human coding, not accuracy against ground-truth labels.



```python
import pandas as pd
import matplotlib.pyplot as plt

persona_raters = ["Cale", "JJ", "Yiqing"]
persona_columns = {
    "Cale": "persona_cale",
    "JJ": "persona_jj",
    "Yiqing": "persona_Yiqing",
}
persona_colors = {"Cale": "#E58B3A", "JJ": "#7B4AA0", "Yiqing": "#1684A5"}
chart_dark = "#32104F"
peer_color = "#AAA5B0"

combined_ratings = []
for question in ["Q7", "Q8"]:
    ratings = pd.read_excel(f"{question}_human_vs_persona_codes.xlsx", sheet_name=question)
    for column in persona_raters + list(persona_columns.values()):
        ratings[column] = ratings[column].astype("string").str.strip()
        ratings.loc[ratings[column].str.lower().isin(["", "nan", "blank"]), column] = pd.NA
    combined_ratings.append(ratings)
combined_ratings = pd.concat(combined_ratings, ignore_index=True)

fig, axes = plt.subplots(1, 3, figsize=(13, 5.8), sharex=True, sharey=True, facecolor="white")
y_positions = [2, 1, 0]
for ax, (intended_person, persona_column) in zip(axes, persona_columns.items()):
    complete = combined_ratings[[persona_column] + persona_raters].dropna()
    agreements = [100 * complete[persona_column].eq(complete[rater]).mean()
                  for rater in persona_raters]

    for y, rater, agreement in zip(y_positions, persona_raters, agreements):
        intended = rater == intended_person
        color = persona_colors[intended_person] if intended else peer_color
        ax.hlines(y, 0, agreement, color="#EEEAF1", linewidth=2, zorder=1)
        ax.scatter(agreement, y, s=125 if intended else 95, color=color,
                   edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(agreement + 2.2, y, f"{agreement:.1f}%", va="center", ha="left",
                fontsize=10, color=persona_colors[intended_person] if intended else "#625D68",
                fontweight="bold" if intended else "normal")

    ax.set_title(f"{intended_person}'s persona", fontsize=14, fontweight="bold",
                 color=persona_colors[intended_person], pad=14)
    ax.set_yticks(y_positions, persona_raters)
    ax.tick_params(axis="y", length=0, labelsize=11, colors=chart_dark, pad=8)
    for label, rater in zip(ax.get_yticklabels(), persona_raters):
        if rater == intended_person:
            label.set_color(persona_colors[intended_person])
            label.set_fontweight("bold")
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
    ax.set_ylim(-0.65, 2.65)
    ax.grid(axis="x", color="#E9E4EC", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ["top", "left", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#D8D0DF")
    ax.tick_params(axis="x", length=0, pad=8, colors=chart_dark)
    ax.text(0.5, -0.22, f"Same {len(complete)} complete responses",
            transform=ax.transAxes, ha="center", va="top", fontsize=9, color="#625D68")

fig.suptitle("Who does each persona's coding match?", fontsize=18,
             fontweight="bold", color=chart_dark, y=0.97)
fig.text(0.5, 0.905, "Q7 + Q8 combined  |  Each dot is exact-label agreement with one person's codes",
         ha="center", fontsize=10.5, color="#5D5365")
fig.text(0.5, 0.07, "Colored dot = person the persona was made for   •   Gray dots = the other two people",
         ha="center", fontsize=10, color="#625D68")
fig.text(0.5, 0.025, "Agreement with human codes is a similarity measure, not accuracy against ground truth.",
         ha="center", fontsize=9, color="#625D68")
fig.supxlabel("Share of responses with an exact code match", y=0.13, color=chart_dark)
fig.subplots_adjust(left=0.10, right=0.98, top=0.82, bottom=0.25, wspace=0.33)
fig.savefig("persona_target_vs_peer_baseline.png", dpi=240, bbox_inches="tight")
plt.show()

```


    
![png](nlp_final_cohen_kappa_files/nlp_final_cohen_kappa_6_0.png)
    


## RQ2: How Do Persona-Generated Interpretations Compare with Human Evaluations?

The combined Q7 + Q8 analysis below compares exact thematic-code agreement for the three human readers and the three available persona-generated coding columns. The agreement matrix shows which pairs converge; the stacked bars show how many distinct interpretations humans, persona outputs, and all six coders assign to the same response. Here, interpretive uncertainty is operationalized as disagreement across coders, not as a model's self-reported confidence. Only responses with all six codes are included so comparisons use the same items.

**Reading the results:** higher agreement among persona outputs means those outputs are more alike, not necessarily more accurate. The workbook contains persona-coded outputs but no model identifiers or confidence scores, so this analysis cannot distinguish underlying LLMs or measure model-specific/self-reported uncertainty.



```python
import pandas as pd
import matplotlib.pyplot as plt
from itertools import combinations
from IPython.display import display

rq2_humans = ["Cale", "JJ", "Yiqing"]
rq2_personas = ["persona_cale", "persona_jj", "persona_Yiqing"]
rq2_coders = rq2_humans + rq2_personas
rq2_labels = ["Cale", "JJ", "Yiqing", "Persona: Cale", "Persona: JJ", "Persona: Yiqing"]
rq2_colors = {"Cale": "#E58B3A", "JJ": "#7B4AA0", "Yiqing": "#1684A5"}

rq2_frames = []
for question in ["Q7", "Q8"]:
    ratings = pd.read_excel(f"{question}_human_vs_persona_codes.xlsx", sheet_name=question)
    for column in rq2_coders:
        ratings[column] = ratings[column].astype("string").str.strip()
        ratings.loc[ratings[column].str.lower().isin(["", "nan", "blank"]), column] = pd.NA
    rq2_frames.append(ratings[rq2_coders])
rq2_data = pd.concat(rq2_frames, ignore_index=True).dropna(subset=rq2_coders)
rq2_n = len(rq2_data)

# Use the same complete response set for every pairwise estimate.
rq2_matrix = pd.DataFrame(index=rq2_coders, columns=rq2_coders, dtype=float)
for coder_a in rq2_coders:
    for coder_b in rq2_coders:
        rq2_matrix.loc[coder_a, coder_b] = 100 * rq2_data[coder_a].eq(rq2_data[coder_b]).mean()

rq2_pair_groups = {
    "Human–human": list(combinations(rq2_humans, 2)),
    "Human–persona": [(human, persona) for human in rq2_humans for persona in rq2_personas],
    "Persona–persona": list(combinations(rq2_personas, 2)),
}
rq2_summary = pd.DataFrame([
    {
        "Comparison group": group,
        "Mean exact agreement (%)": round(
            sum(rq2_matrix.loc[a, b] for a, b in pairs) / len(pairs), 1
        ),
        "Pair comparisons": len(pairs),
        "Responses per pair": rq2_n,
    }
    for group, pairs in rq2_pair_groups.items()
])

rq2_groups = {
    "Human readers": rq2_humans,
    "Persona outputs": rq2_personas,
    "All six coders": rq2_coders,
}
rq2_spread = pd.DataFrame(index=list(range(1, 5)), columns=rq2_groups, dtype=float)
for group, columns in rq2_groups.items():
    distinct_codes = rq2_data[columns].nunique(axis=1)
    percentages = distinct_codes.value_counts(normalize=True).mul(100)
    rq2_spread[group] = [percentages.get(n_codes, 0) for n_codes in rq2_spread.index]
rq2_spread.index.name = "Distinct codes on a response"
rq2_spread = rq2_spread.reset_index()

fig, (ax_matrix, ax_spread) = plt.subplots(
    1, 2, figsize=(15, 8), gridspec_kw={"width_ratios": [1.15, 1]}, facecolor="white"
)
fig.patch.set_facecolor("white")

# Pairwise exact agreement heatmap.
image = ax_matrix.imshow(rq2_matrix.to_numpy(), cmap="Purples", vmin=50, vmax=100, aspect="equal")
ax_matrix.set_xticks(range(len(rq2_coders)), rq2_labels, rotation=45, ha="right")
ax_matrix.set_yticks(range(len(rq2_coders)), rq2_labels)
ax_matrix.tick_params(length=0, labelsize=9, colors="#32104F")
ax_matrix.set_title("Pairwise exact-code agreement", fontsize=13, fontweight="bold", color="#32104F", pad=15)
for row in range(len(rq2_coders)):
    for column in range(len(rq2_coders)):
        value = rq2_matrix.iloc[row, column]
        text_color = "white" if value >= 78 else "#32104F"
        ax_matrix.text(column, row, f"{value:.0f}%", ha="center", va="center",
                       fontsize=8.5, color=text_color, fontweight="bold" if row == column else "normal")
# Delineate human readers from persona-generated columns.
ax_matrix.axhline(2.5, color="white", linewidth=2)
ax_matrix.axvline(2.5, color="white", linewidth=2)
colorbar = fig.colorbar(image, ax=ax_matrix, fraction=0.046, pad=0.04)
colorbar.set_label("Exact agreement (%)", color="#32104F")
colorbar.ax.tick_params(colors="#32104F", length=0)

# Response-level code diversity as a descriptive proxy for interpretive uncertainty.
diversity_colors = {1: "#238A8D", 2: "#E9B44C", 3: "#D06B55", 4: "#8061A8"}
left = [0.0] * len(rq2_groups)
for code_count in rq2_spread["Distinct codes on a response"]:
    values = [rq2_spread.loc[rq2_spread["Distinct codes on a response"] == code_count, group].iloc[0]
              for group in rq2_groups]
    bars = ax_spread.barh(
        list(rq2_groups.keys()), values, left=left, color=diversity_colors[code_count],
        edgecolor="white", linewidth=1, label=("1 code (unanimous)" if code_count == 1 else f"{code_count} distinct codes")
    )
    for index, (bar, value) in enumerate(zip(bars, values)):
        if value >= 7:
            ax_spread.text(left[index] + value / 2, bar.get_y() + bar.get_height() / 2,
                           f"{value:.0f}%", ha="center", va="center", fontsize=9,
                           color="white" if code_count in (1, 3, 4) else "#32104F", fontweight="bold")
    left = [a + b for a, b in zip(left, values)]
ax_spread.set_xlim(0, 100)
ax_spread.set_xticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
ax_spread.set_xlabel("Share of complete responses", color="#32104F", labelpad=10)
ax_spread.set_title("How many different codes per response?", fontsize=13, fontweight="bold", color="#32104F", pad=15)
ax_spread.tick_params(axis="y", length=0, labelsize=10, colors="#32104F", pad=10)
ax_spread.tick_params(axis="x", length=0, colors="#32104F", pad=8)
ax_spread.grid(axis="x", color="#E9E4EC", linewidth=0.8)
ax_spread.set_axisbelow(True)
for spine in ["top", "left", "right"]:
    ax_spread.spines[spine].set_visible(False)
ax_spread.spines["bottom"].set_color("#D8D0DF")
ax_spread.legend(title="Distinct codes", frameon=False, loc="lower center",
                 bbox_to_anchor=(0.5, -0.34), ncol=2, fontsize=9, title_fontsize=9)

fig.suptitle("Human and persona-generated interpretations: agreement and divergence",
             fontsize=17, fontweight="bold", color="#32104F", y=0.98)
fig.text(0.5, 0.925,
         f"Q7 + Q8 combined  |  Same {rq2_n} responses with complete codes from all six coders",
         ha="center", fontsize=10.5, color="#5D5365")
fig.text(0.5, 0.035,
         "Disagreement is used as a proxy for interpretive uncertainty; it does not measure model confidence or correctness.",
         ha="center", fontsize=9, color="#625D68")
fig.subplots_adjust(left=0.11, right=0.97, top=0.84, bottom=0.24, wspace=0.42)
fig.savefig("rq2_human_persona_agreement.png", dpi=240, bbox_inches="tight")
plt.show()

display(rq2_summary)
display(rq2_spread.rename(columns={1: "1 code (%)", 2: "2 codes (%)", 3: "3 codes (%)", 4: "4 codes (%)"}))

```


    
![png](nlp_final_cohen_kappa_files/nlp_final_cohen_kappa_8_0.png)
    



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Comparison group</th>
      <th>Mean exact agreement (%)</th>
      <th>Pair comparisons</th>
      <th>Responses per pair</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Human–human</td>
      <td>68.9</td>
      <td>3</td>
      <td>665</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Human–persona</td>
      <td>64.7</td>
      <td>9</td>
      <td>665</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Persona–persona</td>
      <td>87.6</td>
      <td>3</td>
      <td>665</td>
    </tr>
  </tbody>
</table>
</div>



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Distinct codes on a response</th>
      <th>Human readers</th>
      <th>Persona outputs</th>
      <th>All six coders</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>55.639098</td>
      <td>82.556391</td>
      <td>43.308271</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>39.699248</td>
      <td>15.037594</td>
      <td>38.195489</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>4.661654</td>
      <td>2.406015</td>
      <td>16.390977</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>2.105263</td>
    </tr>
  </tbody>
</table>
</div>


## Q8: Pairwise and Persona Agreement
This cell reads `Q8_human_vs_persona_codes.xlsx`, displays both agreement tables, and exports them as CSV files.


```python
import pandas as pd
from itertools import combinations
from sklearn.metrics import cohen_kappa_score

q8_ratings = pd.read_excel("Q8_human_vs_persona_codes.xlsx", sheet_name="Q8")
q8_raters = ["Cale", "JJ", "Yiqing"]
q8_persona_pairs = [("Cale", "persona_cale"), ("JJ", "persona_jj"),
                    ("Yiqing", "persona_Yiqing")]
q8_labels = ["Biospherism", "Altruism", "Egoism", "Hedonism",
             "Security/Safety", "No Classification Category"]
q8_comparisons = list(combinations(q8_raters, 2)) + q8_persona_pairs

for column in set(sum(([a, b] for a, b in q8_comparisons), [])):
    q8_ratings[column] = q8_ratings[column].astype("string").str.strip()
    q8_ratings.loc[q8_ratings[column].str.lower().isin(["", "nan", "blank"]), column] = pd.NA

q8_summary_rows = []
q8_theme_rows = []
for column_a, column_b in q8_comparisons:
    paired = q8_ratings.dropna(subset=[column_a, column_b])
    comparison = f"{column_a} vs {column_b}"
    q8_summary_rows.append({
        "Comparison": comparison,
        "N paired items": len(paired),
        "Exact agreement %": round((paired[column_a] == paired[column_b]).mean() * 100, 1),
        "Cohen's kappa": round(cohen_kappa_score(paired[column_a], paired[column_b]), 3),
    })

    for label in q8_labels:
        a_is_label = paired[column_a] == label
        b_is_label = paired[column_b] == label
        q8_theme_rows.append({
            "Comparison": comparison,
            "Thematic code": label,
            "N paired items": len(paired),
            "Theme yes/no agreement %": round((a_is_label == b_is_label).mean() * 100, 1),
            "Both assigned code n": int((a_is_label & b_is_label).sum()),
            "Both assigned code %": round((a_is_label & b_is_label).mean() * 100, 1),
        })

q8_pairwise_agreement = pd.DataFrame(q8_summary_rows)
q8_thematic_agreement = pd.DataFrame(q8_theme_rows)
q8_pairwise_agreement.to_csv("Q8_pairwise_agreement.csv", index=False)
q8_thematic_agreement.to_csv("Q8_thematic_agreement.csv", index=False)

display(q8_pairwise_agreement)
display(q8_thematic_agreement)

```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Comparison</th>
      <th>N paired items</th>
      <th>Exact agreement %</th>
      <th>Cohen's kappa</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Cale vs JJ</td>
      <td>335</td>
      <td>81.5</td>
      <td>0.778</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Cale vs Yiqing</td>
      <td>337</td>
      <td>64.4</td>
      <td>0.572</td>
    </tr>
    <tr>
      <th>2</th>
      <td>JJ vs Yiqing</td>
      <td>335</td>
      <td>64.5</td>
      <td>0.576</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Cale vs persona_cale</td>
      <td>337</td>
      <td>68.0</td>
      <td>0.614</td>
    </tr>
    <tr>
      <th>4</th>
      <td>JJ vs persona_jj</td>
      <td>335</td>
      <td>69.6</td>
      <td>0.632</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Yiqing vs persona_Yiqing</td>
      <td>337</td>
      <td>57.3</td>
      <td>0.499</td>
    </tr>
  </tbody>
</table>
</div>



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Comparison</th>
      <th>Thematic code</th>
      <th>N paired items</th>
      <th>Theme yes/no agreement %</th>
      <th>Both assigned code n</th>
      <th>Both assigned code %</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Cale vs JJ</td>
      <td>Biospherism</td>
      <td>335</td>
      <td>95.5</td>
      <td>52</td>
      <td>15.5</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Cale vs JJ</td>
      <td>Altruism</td>
      <td>335</td>
      <td>91.9</td>
      <td>41</td>
      <td>12.2</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Cale vs JJ</td>
      <td>Egoism</td>
      <td>335</td>
      <td>93.7</td>
      <td>46</td>
      <td>13.7</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Cale vs JJ</td>
      <td>Hedonism</td>
      <td>335</td>
      <td>94.0</td>
      <td>51</td>
      <td>15.2</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Cale vs JJ</td>
      <td>Security/Safety</td>
      <td>335</td>
      <td>95.8</td>
      <td>47</td>
      <td>14.0</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Cale vs JJ</td>
      <td>No Classification Category</td>
      <td>335</td>
      <td>91.9</td>
      <td>36</td>
      <td>10.7</td>
    </tr>
    <tr>
      <th>6</th>
      <td>Cale vs Yiqing</td>
      <td>Biospherism</td>
      <td>337</td>
      <td>94.1</td>
      <td>46</td>
      <td>13.6</td>
    </tr>
    <tr>
      <th>7</th>
      <td>Cale vs Yiqing</td>
      <td>Altruism</td>
      <td>337</td>
      <td>75.7</td>
      <td>32</td>
      <td>9.5</td>
    </tr>
    <tr>
      <th>8</th>
      <td>Cale vs Yiqing</td>
      <td>Egoism</td>
      <td>337</td>
      <td>85.8</td>
      <td>12</td>
      <td>3.6</td>
    </tr>
    <tr>
      <th>9</th>
      <td>Cale vs Yiqing</td>
      <td>Hedonism</td>
      <td>337</td>
      <td>93.2</td>
      <td>49</td>
      <td>14.5</td>
    </tr>
    <tr>
      <th>10</th>
      <td>Cale vs Yiqing</td>
      <td>Security/Safety</td>
      <td>337</td>
      <td>93.5</td>
      <td>33</td>
      <td>9.8</td>
    </tr>
    <tr>
      <th>11</th>
      <td>Cale vs Yiqing</td>
      <td>No Classification Category</td>
      <td>337</td>
      <td>86.6</td>
      <td>45</td>
      <td>13.4</td>
    </tr>
    <tr>
      <th>12</th>
      <td>JJ vs Yiqing</td>
      <td>Biospherism</td>
      <td>335</td>
      <td>93.7</td>
      <td>44</td>
      <td>13.1</td>
    </tr>
    <tr>
      <th>13</th>
      <td>JJ vs Yiqing</td>
      <td>Altruism</td>
      <td>335</td>
      <td>77.3</td>
      <td>39</td>
      <td>11.6</td>
    </tr>
    <tr>
      <th>14</th>
      <td>JJ vs Yiqing</td>
      <td>Egoism</td>
      <td>335</td>
      <td>83.6</td>
      <td>15</td>
      <td>4.5</td>
    </tr>
    <tr>
      <th>15</th>
      <td>JJ vs Yiqing</td>
      <td>Hedonism</td>
      <td>335</td>
      <td>91.6</td>
      <td>46</td>
      <td>13.7</td>
    </tr>
    <tr>
      <th>16</th>
      <td>JJ vs Yiqing</td>
      <td>Security/Safety</td>
      <td>335</td>
      <td>94.0</td>
      <td>36</td>
      <td>10.7</td>
    </tr>
    <tr>
      <th>17</th>
      <td>JJ vs Yiqing</td>
      <td>No Classification Category</td>
      <td>335</td>
      <td>88.7</td>
      <td>36</td>
      <td>10.7</td>
    </tr>
    <tr>
      <th>18</th>
      <td>Cale vs persona_cale</td>
      <td>Biospherism</td>
      <td>337</td>
      <td>92.9</td>
      <td>56</td>
      <td>16.6</td>
    </tr>
    <tr>
      <th>19</th>
      <td>Cale vs persona_cale</td>
      <td>Altruism</td>
      <td>337</td>
      <td>86.9</td>
      <td>16</td>
      <td>4.7</td>
    </tr>
    <tr>
      <th>20</th>
      <td>Cale vs persona_cale</td>
      <td>Egoism</td>
      <td>337</td>
      <td>86.6</td>
      <td>32</td>
      <td>9.5</td>
    </tr>
    <tr>
      <th>21</th>
      <td>Cale vs persona_cale</td>
      <td>Hedonism</td>
      <td>337</td>
      <td>91.7</td>
      <td>50</td>
      <td>14.8</td>
    </tr>
    <tr>
      <th>22</th>
      <td>Cale vs persona_cale</td>
      <td>Security/Safety</td>
      <td>337</td>
      <td>90.5</td>
      <td>40</td>
      <td>11.9</td>
    </tr>
    <tr>
      <th>23</th>
      <td>Cale vs persona_cale</td>
      <td>No Classification Category</td>
      <td>337</td>
      <td>87.2</td>
      <td>35</td>
      <td>10.4</td>
    </tr>
    <tr>
      <th>24</th>
      <td>JJ vs persona_jj</td>
      <td>Biospherism</td>
      <td>335</td>
      <td>92.5</td>
      <td>53</td>
      <td>15.8</td>
    </tr>
    <tr>
      <th>25</th>
      <td>JJ vs persona_jj</td>
      <td>Altruism</td>
      <td>335</td>
      <td>88.7</td>
      <td>34</td>
      <td>10.1</td>
    </tr>
    <tr>
      <th>26</th>
      <td>JJ vs persona_jj</td>
      <td>Egoism</td>
      <td>335</td>
      <td>85.7</td>
      <td>37</td>
      <td>11.0</td>
    </tr>
    <tr>
      <th>27</th>
      <td>JJ vs persona_jj</td>
      <td>Hedonism</td>
      <td>335</td>
      <td>90.7</td>
      <td>46</td>
      <td>13.7</td>
    </tr>
    <tr>
      <th>28</th>
      <td>JJ vs persona_jj</td>
      <td>Security/Safety</td>
      <td>335</td>
      <td>90.7</td>
      <td>45</td>
      <td>13.4</td>
    </tr>
    <tr>
      <th>29</th>
      <td>JJ vs persona_jj</td>
      <td>No Classification Category</td>
      <td>335</td>
      <td>90.7</td>
      <td>18</td>
      <td>5.4</td>
    </tr>
    <tr>
      <th>30</th>
      <td>Yiqing vs persona_Yiqing</td>
      <td>Biospherism</td>
      <td>337</td>
      <td>90.2</td>
      <td>47</td>
      <td>13.9</td>
    </tr>
    <tr>
      <th>31</th>
      <td>Yiqing vs persona_Yiqing</td>
      <td>Altruism</td>
      <td>337</td>
      <td>75.1</td>
      <td>23</td>
      <td>6.8</td>
    </tr>
    <tr>
      <th>32</th>
      <td>Yiqing vs persona_Yiqing</td>
      <td>Egoism</td>
      <td>337</td>
      <td>80.1</td>
      <td>18</td>
      <td>5.3</td>
    </tr>
    <tr>
      <th>33</th>
      <td>Yiqing vs persona_Yiqing</td>
      <td>Hedonism</td>
      <td>337</td>
      <td>91.7</td>
      <td>45</td>
      <td>13.4</td>
    </tr>
    <tr>
      <th>34</th>
      <td>Yiqing vs persona_Yiqing</td>
      <td>Security/Safety</td>
      <td>337</td>
      <td>91.1</td>
      <td>31</td>
      <td>9.2</td>
    </tr>
    <tr>
      <th>35</th>
      <td>Yiqing vs persona_Yiqing</td>
      <td>No Classification Category</td>
      <td>337</td>
      <td>86.4</td>
      <td>29</td>
      <td>8.6</td>
    </tr>
  </tbody>
</table>
</div>


## Responses with the Most Coding Disagreement
This ranks individual Q7 and Q8 responses by how many coder pairs assigned different thematic codes. Ties are ranked by the number of distinct codes. It displays the top 25 disagreements; the response number points to the row in the corresponding CSV.


```python
import pandas as pd
from itertools import combinations

response_files = {
    "Q7": "NLP_final_proj_joint(Q7).csv",
    "Q8": "NLP_final_proj_joint(Q8).csv",
}
response_raters = ["Cale", "JJ", "Yiqing"]
disagreement_rows = []

for question, csv_path in response_files.items():
    ratings = pd.read_csv(csv_path, encoding="cp1252")
    response_column = question
    for rater in response_raters:
        ratings[rater] = ratings[rater].astype("string").str.strip()
        ratings.loc[ratings[rater].str.lower().isin(["", "nan", "blank"]), rater] = pd.NA

    for row_number, (_, row) in enumerate(ratings.iterrows(), start=1):
        assigned = [row[rater] for rater in response_raters if pd.notna(row[rater])]
        if len(assigned) < 2:
            continue
        pair_disagreements = sum(a != b for a, b in combinations(assigned, 2))
        if pair_disagreements == 0:
            continue
        disagreement_rows.append({
            "Question": question,
            "Response #": row_number,
            "Response": row[response_column],
            **{rater: row[rater] for rater in response_raters},
            "Coders rated": len(assigned),
            "Distinct codes": len(set(assigned)),
            "Coder pairs disagreeing": pair_disagreements,
        })

response_disagreement = pd.DataFrame(disagreement_rows)
response_disagreement = response_disagreement.sort_values(
    ["Coder pairs disagreeing", "Distinct codes"], ascending=False
).reset_index(drop=True)
display(response_disagreement.head(25))
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Question</th>
      <th>Response #</th>
      <th>Response</th>
      <th>Cale</th>
      <th>JJ</th>
      <th>Yiqing</th>
      <th>Coders rated</th>
      <th>Distinct codes</th>
      <th>Coder pairs disagreeing</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Q7</td>
      <td>61</td>
      <td>During heatwave nights, darkness might discour...</td>
      <td>Egoism</td>
      <td>Security/Safety</td>
      <td>Biospherism</td>
      <td>3</td>
      <td>3</td>
      <td>3</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Q7</td>
      <td>68</td>
      <td>Farm stands and early-morning markets in rural...</td>
      <td>Egoism</td>
      <td>Security/Safety</td>
      <td>Altruism</td>
      <td>3</td>
      <td>3</td>
      <td>3</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Q7</td>
      <td>76</td>
      <td>Fireflies may increase in number, but if resid...</td>
      <td>Altruism</td>
      <td>Security/Safety</td>
      <td>Biospherism</td>
      <td>3</td>
      <td>3</td>
      <td>3</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Q7</td>
      <td>86</td>
      <td>Guests at lodges or ranch stays may wander int...</td>
      <td>Egoism</td>
      <td>Security/Safety</td>
      <td>Altruism</td>
      <td>3</td>
      <td>3</td>
      <td>3</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Q7</td>
      <td>118</td>
      <td>I live in the county, not town so night sky im...</td>
      <td>Biospherism</td>
      <td>Security/Safety</td>
      <td>Altruism</td>
      <td>3</td>
      <td>3</td>
      <td>3</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Q7</td>
      <td>127</td>
      <td>I worry about septic system maintenance. An il...</td>
      <td>Egoism</td>
      <td>Security/Safety</td>
      <td>Altruism</td>
      <td>3</td>
      <td>3</td>
      <td>3</td>
    </tr>
    <tr>
      <th>6</th>
      <td>Q7</td>
      <td>152</td>
      <td>I'm concerned that absolute darkness encourage...</td>
      <td>Egoism</td>
      <td>Security/Safety</td>
      <td>Altruism</td>
      <td>3</td>
      <td>3</td>
      <td>3</td>
    </tr>
    <tr>
      <th>7</th>
      <td>Q7</td>
      <td>153</td>
      <td>I'm concerned that turning off the barn lights...</td>
      <td>Egoism</td>
      <td>Security/Safety</td>
      <td>No Classification Category</td>
      <td>3</td>
      <td>3</td>
      <td>3</td>
    </tr>
    <tr>
      <th>8</th>
      <td>Q7</td>
      <td>185</td>
      <td>More observatory visitors may come, but if nea...</td>
      <td>Egoism</td>
      <td>Security/Safety</td>
      <td>Altruism</td>
      <td>3</td>
      <td>3</td>
      <td>3</td>
    </tr>
    <tr>
      <th>9</th>
      <td>Q7</td>
      <td>190</td>
      <td>My cabin is on a cattle guard; I need to see i...</td>
      <td>Egoism</td>
      <td>Biospherism</td>
      <td>No Classification Category</td>
      <td>3</td>
      <td>3</td>
      <td>3</td>
    </tr>
    <tr>
      <th>10</th>
      <td>Q7</td>
      <td>231</td>
      <td>Ranchers may not be able to spot injured cattl...</td>
      <td>Egoism</td>
      <td>Security/Safety</td>
      <td>Altruism</td>
      <td>3</td>
      <td>3</td>
      <td>3</td>
    </tr>
    <tr>
      <th>11</th>
      <td>Q7</td>
      <td>282</td>
      <td>Stargazers' vehicles may stray onto private ra...</td>
      <td>Egoism</td>
      <td>Security/Safety</td>
      <td>Altruism</td>
      <td>3</td>
      <td>3</td>
      <td>3</td>
    </tr>
    <tr>
      <th>12</th>
      <td>Q7</td>
      <td>303</td>
      <td>Unlit alleys becoming new dumping grounds for ...</td>
      <td>Altruism</td>
      <td>Security/Safety</td>
      <td>No Classification Category</td>
      <td>3</td>
      <td>3</td>
      <td>3</td>
    </tr>
    <tr>
      <th>13</th>
      <td>Q7</td>
      <td>330</td>
      <td>Without outdoor transitional light, those retu...</td>
      <td>Hedonism</td>
      <td>Security/Safety</td>
      <td>Altruism</td>
      <td>3</td>
      <td>3</td>
      <td>3</td>
    </tr>
    <tr>
      <th>14</th>
      <td>Q8</td>
      <td>39</td>
      <td>Distributing wildlife-proof garbage containers...</td>
      <td>Egoism</td>
      <td>Biospherism</td>
      <td>No Classification Category</td>
      <td>3</td>
      <td>3</td>
      <td>3</td>
    </tr>
    <tr>
      <th>15</th>
      <td>Q8</td>
      <td>40</td>
      <td>Maintaining brighter lighting exclusively alon...</td>
      <td>Security/Safety</td>
      <td>Egoism</td>
      <td>Altruism</td>
      <td>3</td>
      <td>3</td>
      <td>3</td>
    </tr>
    <tr>
      <th>16</th>
      <td>Q8</td>
      <td>55</td>
      <td>I participate in regional dark-sky preservatio...</td>
      <td>Security/Safety</td>
      <td>Biospherism</td>
      <td>Altruism</td>
      <td>3</td>
      <td>3</td>
      <td>3</td>
    </tr>
    <tr>
      <th>17</th>
      <td>Q8</td>
      <td>56</td>
      <td>I approve zone-specific light reduction that p...</td>
      <td>Security/Safety</td>
      <td>Biospherism</td>
      <td>Altruism</td>
      <td>3</td>
      <td>3</td>
      <td>3</td>
    </tr>
    <tr>
      <th>18</th>
      <td>Q8</td>
      <td>84</td>
      <td>We already follow dark skies initiative</td>
      <td>No Classification Category</td>
      <td>Biospherism</td>
      <td>Altruism</td>
      <td>3</td>
      <td>3</td>
      <td>3</td>
    </tr>
    <tr>
      <th>19</th>
      <td>Q8</td>
      <td>86</td>
      <td>If all national forests and wilderness areas w...</td>
      <td>No Classification Category</td>
      <td>Biospherism</td>
      <td>Altruism</td>
      <td>3</td>
      <td>3</td>
      <td>3</td>
    </tr>
    <tr>
      <th>20</th>
      <td>Q8</td>
      <td>135</td>
      <td>I am actively trying to reduce lighting in my ...</td>
      <td>No Classification Category</td>
      <td>Egoism</td>
      <td>Altruism</td>
      <td>3</td>
      <td>3</td>
      <td>3</td>
    </tr>
    <tr>
      <th>21</th>
      <td>Q8</td>
      <td>146</td>
      <td>When reduction is integrated with distributed ...</td>
      <td>No Classification Category</td>
      <td>Security/Safety</td>
      <td>Altruism</td>
      <td>3</td>
      <td>3</td>
      <td>3</td>
    </tr>
    <tr>
      <th>22</th>
      <td>Q8</td>
      <td>159</td>
      <td>When all reduction is done via smart, stepless...</td>
      <td>No Classification Category</td>
      <td>Egoism</td>
      <td>Altruism</td>
      <td>3</td>
      <td>3</td>
      <td>3</td>
    </tr>
    <tr>
      <th>23</th>
      <td>Q8</td>
      <td>166</td>
      <td>Realizing that light at night disrupts melaton...</td>
      <td>Hedonism</td>
      <td>Egoism</td>
      <td>No Classification Category</td>
      <td>3</td>
      <td>3</td>
      <td>3</td>
    </tr>
    <tr>
      <th>24</th>
      <td>Q8</td>
      <td>200</td>
      <td>When subsidies for taxis and ride-hailing serv...</td>
      <td>No Classification Category</td>
      <td>Egoism</td>
      <td>Altruism</td>
      <td>3</td>
      <td>3</td>
      <td>3</td>
    </tr>
  </tbody>
</table>
</div>


## Human Coder Percent Agreement: Q7 and Q8
This compares exact thematic-code agreement for all three human coders together and for each human-coder pair. It reports Q7, Q8, and both questions combined; blank ratings are excluded from each comparison's denominator. Persona ratings are not included.


```python
import pandas as pd
import matplotlib.pyplot as plt
from itertools import combinations

agreement_files = {
    "Q7": "NLP_final_proj_joint(Q7).csv",
    "Q8": "NLP_final_proj_joint(Q8).csv",
}
agreement_raters = ["Cale", "JJ", "Yiqing"]
agreement_frames = []
for question, csv_path in agreement_files.items():
    ratings = pd.read_csv(csv_path, encoding="cp1252")
    ratings["Question"] = question
    for rater in agreement_raters:
        ratings[rater] = ratings[rater].astype("string").str.strip()
        ratings.loc[ratings[rater].str.lower().isin(["", "nan", "blank"]), rater] = pd.NA
    agreement_frames.append(ratings)

human_agreement_data = pd.concat(agreement_frames, ignore_index=True)
agreement_comparisons = [("All three coders", agreement_raters)] + [
    (f"{rater_a} vs {rater_b}", [rater_a, rater_b])
    for rater_a, rater_b in combinations(agreement_raters, 2)
]
agreement_rows = []
for question in ["Q7", "Q8", "Q7 + Q8"]:
    question_data = (
        human_agreement_data if question == "Q7 + Q8"
        else human_agreement_data.loc[human_agreement_data["Question"] == question]
    )
    for comparison, columns in agreement_comparisons:
        paired = question_data.dropna(subset=columns)
        if comparison == "All three coders":
            n_agree = int(paired[columns].nunique(axis=1).eq(1).sum())
        else:
            n_agree = int(paired[columns[0]].eq(paired[columns[1]]).sum())
        agreement_rows.append({
            "Question(s)": question,
            "Comparison": comparison,
            "Agreed items": n_agree,
            "Items compared": len(paired),
            "Percent agreement": round(n_agree / len(paired) * 100, 1) if len(paired) else float("nan"),
        })

human_percent_agreement = pd.DataFrame(agreement_rows)
display(human_percent_agreement)

combined_agreement = human_percent_agreement.loc[
    human_percent_agreement["Question(s)"] == "Q7 + Q8"
]
fig, ax = plt.subplots(figsize=(10, 5.5))
fig.patch.set_facecolor("#F7F8FA")
ax.set_facecolor("#F7F8FA")
bars = ax.barh(
    combined_agreement["Comparison"],
    combined_agreement["Percent agreement"],
    color=["#34495E", "#E58B3A", "#3568A8", "#2A9D8F"],
    height=0.62,
)
ax.bar_label(bars, labels=[f"{value:.1f}%" for value in combined_agreement["Percent agreement"]],
             padding=7, fontsize=11, fontweight="bold", color="#20242A")
ax.set_xlim(0, 110)
ax.set_xlabel("Exact thematic-code agreement (%)")
ax.set_title("Human Coder Agreement Across Q7 + Q8", fontsize=16, fontweight="bold", pad=15)
ax.grid(axis="x", linestyle=":", alpha=0.6)
ax.set_axisbelow(True)
for spine in ["top", "right", "left"]:
    ax.spines[spine].set_visible(False)
plt.tight_layout()
fig.savefig("q7_q8_human_percent_agreement.png", dpi=200, bbox_inches="tight")
plt.show()
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Question(s)</th>
      <th>Comparison</th>
      <th>Agreed items</th>
      <th>Items compared</th>
      <th>Percent agreement</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Q7</td>
      <td>All three coders</td>
      <td>177</td>
      <td>331</td>
      <td>53.5</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Q7</td>
      <td>Cale vs JJ</td>
      <td>278</td>
      <td>331</td>
      <td>84.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Q7</td>
      <td>Cale vs Yiqing</td>
      <td>209</td>
      <td>333</td>
      <td>62.8</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Q7</td>
      <td>JJ vs Yiqing</td>
      <td>185</td>
      <td>331</td>
      <td>55.9</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Q8</td>
      <td>All three coders</td>
      <td>194</td>
      <td>335</td>
      <td>57.9</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Q8</td>
      <td>Cale vs JJ</td>
      <td>273</td>
      <td>335</td>
      <td>81.5</td>
    </tr>
    <tr>
      <th>6</th>
      <td>Q8</td>
      <td>Cale vs Yiqing</td>
      <td>217</td>
      <td>337</td>
      <td>64.4</td>
    </tr>
    <tr>
      <th>7</th>
      <td>Q8</td>
      <td>JJ vs Yiqing</td>
      <td>216</td>
      <td>335</td>
      <td>64.5</td>
    </tr>
    <tr>
      <th>8</th>
      <td>Q7 + Q8</td>
      <td>All three coders</td>
      <td>371</td>
      <td>666</td>
      <td>55.7</td>
    </tr>
    <tr>
      <th>9</th>
      <td>Q7 + Q8</td>
      <td>Cale vs JJ</td>
      <td>551</td>
      <td>666</td>
      <td>82.7</td>
    </tr>
    <tr>
      <th>10</th>
      <td>Q7 + Q8</td>
      <td>Cale vs Yiqing</td>
      <td>426</td>
      <td>670</td>
      <td>63.6</td>
    </tr>
    <tr>
      <th>11</th>
      <td>Q7 + Q8</td>
      <td>JJ vs Yiqing</td>
      <td>401</td>
      <td>666</td>
      <td>60.2</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](nlp_final_cohen_kappa_files/nlp_final_cohen_kappa_14_1.png)
    


## Heatwave Response: Coder Comparison
This graphic shows the Q7 code assigned by each coder to the heatwave response, followed by whether the three coders agreed.


```python
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

heatwave_response = (
    "During heatwave nights, darkness might discourage opening windows for natural cooling, "
    "raising air-conditioning energy use."
)
heatwave_ratings = pd.read_csv("NLP_final_proj_joint(Q7).csv", encoding="cp1252")
heatwave_match = heatwave_ratings.loc[heatwave_ratings["Q7"] == heatwave_response]
if len(heatwave_match) != 1:
    raise ValueError(f"Expected exactly one matching Q7 response; found {len(heatwave_match)}.")

heatwave_raters = ["Cale", "JJ", "Yiqing"]
heatwave_codes = heatwave_match.iloc[0][heatwave_raters].astype("string").str.strip()
if heatwave_codes.isna().any():
    raise ValueError("All three coders must have a code for this response to compare agreement.")
all_agree = heatwave_codes.nunique() == 1

code_colors = {
    "Biospherism": "#2A9D8F",
    "Altruism": "#E9C46A",
    "Egoism": "#E76F51",
    "Hedonism": "#8E6CBB",
    "Security/Safety": "#3568A8",
    "No Classification Category": "#777777",
}
fig, ax = plt.subplots(figsize=(12, 5.8))
fig.patch.set_facecolor("#F7F8FA")
ax.set_facecolor("#F7F8FA")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")
ax.text(0.5, 0.94, "Q7 CODER COMPARISON", ha="center", va="center",
        fontsize=17, fontweight="bold", color="#20242A")
ax.text(0.5, 0.81, f'“{heatwave_response}”', ha="center", va="center",
        fontsize=11, color="#3D4652", wrap=True, linespacing=1.4)

card_width, card_height, gap = 0.27, 0.27, 0.045
start_x, card_y = (1 - (3 * card_width + 2 * gap)) / 2, 0.39
for index, rater in enumerate(heatwave_raters):
    x = start_x + index * (card_width + gap)
    code = str(heatwave_codes[rater])
    color = code_colors.get(code, "#777777")
    ax.add_patch(FancyBboxPatch(
        (x, card_y), card_width, card_height,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor="white", edgecolor=color, linewidth=2.2,
    ))
    ax.text(x + card_width / 2, card_y + 0.19, rater,
            ha="center", va="center", fontsize=12, fontweight="bold", color="#20242A")
    ax.text(x + card_width / 2, card_y + 0.085, code,
            ha="center", va="center", fontsize=11, fontweight="bold", color=color, wrap=True)

agreement_text = (
    f"All three coders chose the same code: {heatwave_codes.iloc[0]}"
    if all_agree else
    "No full agreement — all three coders chose different codes."
)
agreement_color = "#287A55" if all_agree else "#A33A32"
ax.text(0.5, 0.19, agreement_text, ha="center", va="center",
        fontsize=13, fontweight="bold", color=agreement_color)
fig.savefig("heatwave_response_coder_comparison.png", dpi=200,
            bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()
```


    
![png](nlp_final_cohen_kappa_files/nlp_final_cohen_kappa_16_0.png)
    


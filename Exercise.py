import pandas as pd
import numpy as np

dataset_path = r"C:\Users\User\Documents\Activity_6_Exercise\Most Popular Programming Languages.csv" 

# CONFIG
student_id = 20250598
df = pd.read_csv(dataset_path, encoding="utf-8")
df['Month'] = pd.to_datetime(df['Month'])

# SORT + ASSIGN LANGUAGE
langs = sorted(df.columns.drop('Month'))
lang = langs[(student_id % 1000) % len(langs)]
print("Assigned:", lang)

# ======================
# PART 1
# ======================
d = df[['Month', lang]].rename(columns={lang: 'Pop'})

d['Growth'] = d['Pop'].pct_change() * 100
d['MA'] = d['Pop'].rolling(6).mean()
d['STD'] = d['Pop'].rolling(6).std()

d['Phase'] = np.where(d['Growth'] > 5, 'Growth',
              np.where(d['Growth'] < -5, 'Decline', 'Stable'))

print("\nPart 1 Sample:\n", d.head())
print("\nStats:\n", d['Pop'].describe())

overall = (d['Pop'].iloc[-1] - d['Pop'].iloc[0]) / d['Pop'].iloc[0] * 100
print("\nOverall Growth:", overall)

print("\nPhase Count:\n", d['Phase'].value_counts())


# ======================
# PART 2
# ======================
g = d['Growth']
mean, std = np.nanmean(g), np.nanstd(g)

d['Life'] = np.where((g > 0) & (g < mean), 'Intro',
            np.where(g >= mean, 'Growth',
            np.where(abs(g) <= 1, 'Mature',
            np.where(g < -std, 'Decline', 'Stable'))))

print("\nLifecycle Count:\n", d['Life'].value_counts())
print("Dominant:", d['Life'].value_counts().idxmax())


# ======================
# PART 3
# ======================
lang2 = langs[(langs.index(lang) + 1) % len(langs)]
print("\nSecond Lang:", lang2)

A, B = df[lang], df[lang2]

result = pd.DataFrame({
    "Mean_A": [A.mean()],
    "Mean_B": [B.mean()],
    "Std_A": [A.std()],
    "Std_B": [B.std()],
    "Corr": [np.corrcoef(A, B)[0,1]],
    "Dom_%": [(A > B).sum()/len(A)*100],
    "RPI": [A.mean()/B.mean()]
})

print("\nComparison:\n", result)
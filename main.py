import pandas as pd
import numpy as np

url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

#Level 1 : Exploration
print(df[0:11].to_string())#Display 10 rows
print(df.shape)#Check the shape
print()
print(df.columns)#column names
print()
print(df.dtypes)#data types
print()
print(df.describe().to_string())#describe tells different summary
print()
print(df.isnull().sum())#count missing values

#Level 2; Filtering and Selecting
print(df[["Name","Age","Survived"]])
print()
surv=df[df["Survived"]==1]#filter all passengers who survived
print(surv)
print()
fil=df[(df["Survived"]==1) & (df["Pclass"]==1)]#Filter Pclass 1 and survived
print(fil)
print()
old=df[df["Age"]>60]#all passengers who are older than 60
print(old.to_string())
mr=df[df["Name"].str.contains("Mr.",na=False)]
print(mr.to_string())

#Level 3: Data Cleaning
df["Age"]=df["Age"].fillna(df["Age"].median())
print(df.to_string())#Fill missing Age values with median age

df=df.drop("Cabin", axis=1)#must reassign value
print(df)#Dropping Cabin Value

df=df.dropna()#drops any row with missing rows
print(df.to_string())

df=df.reset_index(drop=True)#resets index after dropping
print(df)

#df.rename(columns={"Pclass":"Passenger Class"},inplace=True)
#print(df)#rename column


#Level 4: Aggregation & GroupBy
avgSurv=df[df["Survived"]==1]
print(avgSurv["Age"].mean())#avg age of survivors
print()
avgNsurv=df[df["Survived"]==0]
print(avgNsurv["Age"].mean())#avg age of non survivors
print()
class1=df[df["Pclass"]==1]
print(f"Passenger in class 1: { class1['PassengerId'].count()}")
class2=df[df["Pclass"]==2]
print(f"Passenger in class 2: { class2['PassengerId'].count()}")
class3=df[df["Pclass"]==3]
print(f"Passenger in class 3: { class3['PassengerId'].count()}")

#finding survival rate by gender (group by sex , mean of survived)
rate=df.groupby("Sex")["Survived"].mean()
print(rate)

#max and min fare paid in each Pclass
maxfare=df.groupby("Pclass")["Fare"].max()
print(f"Max fare is :{ maxfare}")
minfare = df.groupby("Pclass")["Fare"].min()
print(f"Min fare is : {minfare}")

#how many male and female on board
males=df[df["Sex"]=="male"]
print(males["PassengerId"].count())
females=df[df["Sex"]=="female"]
print(females["PassengerId"].count())
#could have done print(df["Sex"].value_counts())
# Level 5: NumPy Integration

# Q21 - Convert Age to NumPy array, find mean, std, median
ages = df["Age"].to_numpy()
print("Mean:", np.mean(ages))
print("Std:", np.std(ages))
print("Median:", np.median(ages))

# Q22 - New column AgeGroup using np.where
df["AgeGroup"] = np.where(df["Age"] < 18, "Child", "Adult")
print(df[["Name", "Age", "AgeGroup"]].head(10))

# Q23 - 25th and 75th percentile of Fare
p25, p75 = np.percentile(df["Fare"], [25, 75])
print(f"25th percentile: {p25}")
print(f"75th percentile: {p75}")

# Q24 - Normalize Fare between 0 and 1
fare = df["Fare"].values
df["FareNormalized"] = (fare - np.min(fare)) / (np.max(fare) - np.min(fare))
print(df[["Fare", "FareNormalized"]].head(10))

# Q25 - Correlation between Age and Fare using np.corrcoef
matrix = np.corrcoef(df["Age"], df["Fare"])
print("Correlation between Age and Fare:", matrix[0][1])